"""Backward-compatible re-export of ``finsight.config``.

New code should import from ``finsight.config`` directly so all modules
share the same packaged ``Settings`` singleton.
"""

from finsight.config import Settings, settings

__all__ = ["Settings", "settings"]
