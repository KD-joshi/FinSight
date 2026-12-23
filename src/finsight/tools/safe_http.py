"""SSRF-safe HTTP fetching and HTML/iXBRL text extraction helpers."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("fd00:ec2::254"),
}
_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
_CHUNK_SIZE = 64 * 1024  # 64 KiB
_STRIP_TAGS = ("script", "style", "noscript", "svg", "iframe", "object", "embed")


class UnsafeURLError(ValueError):
    """Raised when a URL fails scheme, syntax, or SSRF IP validation."""


class DownloadTooLargeError(ValueError):
    """Raised when a remote response exceeds the configured byte cap."""


@dataclass(frozen=True)
class SafeFetchResult:
    final_url: str
    content_type: str
    content: bytes


def _is_blocked_ip(raw_ip: str) -> bool:
    addr = ipaddress.ip_address(raw_ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if addr in _METADATA_IPS:
        return True
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True
    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
        return True
    return False


def _default_resolver(hostname: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    return list({info[4][0] for info in infos if info[4]})


def validate_url(
    url: str,
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> str:
    """Validate that ``url`` is HTTPS and resolves exclusively to public IPs."""
    if not url or not isinstance(url, str):
        raise UnsafeURLError("URL must be a non-empty string.")

    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise UnsafeURLError(f"Only https:// URLs are allowed (got {parsed.scheme!r}).")
    if parsed.username or parsed.password:
        raise UnsafeURLError("Embedded credentials in URLs are not allowed.")
    if not parsed.hostname:
        raise UnsafeURLError("URL is missing a hostname.")

    hostname = parsed.hostname.strip().lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise UnsafeURLError(f"Blocked local hostname: {hostname!r}.")

    port = parsed.port or 443
    resolve_fn = resolver or _default_resolver

    try:
        ip_literal = ipaddress.ip_address(hostname)
        ips = [str(ip_literal)]
    except ValueError:
        try:
            ips = resolve_fn(hostname, port)
        except OSError as exc:
            raise UnsafeURLError(f"Could not resolve hostname {hostname!r}: {exc}") from exc

    if not ips:
        raise UnsafeURLError(f"Hostname {hostname!r} resolved to no IP addresses.")

    for ip_str in ips:
        if _is_blocked_ip(ip_str):
            raise UnsafeURLError(f"Blocked private/internal IP {ip_str} for host {hostname!r}.")

    return url.strip()


def safe_fetch(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = 25 * 1024 * 1024,
    max_redirects: int = 5,
    resolver: Callable[[str, int], list[str]] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> SafeFetchResult:
    """Fetch a URL safely with HTTPS enforcement, redirect re-validation, and byte cap."""
    current_url = validate_url(url, resolver=resolver)

    client_kwargs: dict = {"follow_redirects": False, "timeout": timeout}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for _ in range(max_redirects + 1):
            with client.stream("GET", current_url, headers=headers) as resp:
                if resp.status_code in _REDIRECT_STATUS_CODES:
                    location = resp.headers.get("location")
                    if not location:
                        raise UnsafeURLError("Redirect response missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = validate_url(next_url, resolver=resolver)
                    continue

                resp.raise_for_status()

                content_length = resp.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            raise DownloadTooLargeError(
                                f"Content-Length {content_length} exceeds limit of {max_bytes} bytes."
                            )
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=_CHUNK_SIZE):
                    total += len(chunk)
                    if total > max_bytes:
                        raise DownloadTooLargeError(
                            f"Download exceeded limit of {max_bytes} bytes."
                        )
                    chunks.append(chunk)

                return SafeFetchResult(
                    final_url=str(resp.url),
                    content_type=resp.headers.get("content-type", ""),
                    content=b"".join(chunks),
                )

    raise UnsafeURLError(f"Exceeded maximum redirect hops ({max_redirects}).")


def is_pdf_response(url: str, content_type: str, content: bytes) -> bool:
    """Detect PDF responses via MIME type, magic bytes, or URL path."""
    if "application/pdf" in (content_type or "").lower():
        return True
    if content.startswith(b"%PDF-"):
        return True
    path = urlparse(url).path.lower()
    return path.endswith(".pdf")


def extract_text_from_html(html: str) -> str:
    """Strip HTML/iXBRL markup and boilerplate tags into clean readable text."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in list(soup.find_all(_STRIP_TAGS)):
        tag.decompose()
    # Remove inline XBRL hidden/header blocks that carry non-visible taxonomy noise.
    for tag in list(soup.find_all(True)):
        name = (tag.name or "").lower()
        if name.endswith(":header") or name.endswith(":hidden") or name in {"ix:header", "ix:hidden"}:
            tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)
