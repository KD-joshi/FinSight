"""FinSight CLI — Interactive financial research & SEC filing Q&A.

Uses Pinecone Serverless and the LangGraph Corrective RAG agent.

Usage:
    python -m finsight.main
    python -m finsight.main --namespace sec_filings
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.theme import Theme

from finsight.config import settings

BANNER = r"""
╔═══════════════════════════════════════════════════════════════╗
║   _____ _       ____  _       _     _                        ║
║  |  ___(_)_ __ / ___|(_) __ _| |__ | |_                     ║
║  | |_  | | '_ \\___ \| / _` | '_ \| __|                    ║
║  |  _| | | | | |___) | | (_| | | | | |_                     ║
║  |_|   |_|_| |_|____/|_|\__, |_| |_|\__|                    ║
║                          |___/                               ║
║                                                              ║
║  Agentic RAG for Financial Research & SEC Intelligence       ║
║  Powered by LangGraph • Groq/Gemini/Cohere • Pinecone        ║
╚═══════════════════════════════════════════════════════════════╝
"""

FINSIGHT_THEME = Theme({
    "info": "dim cyan",
    "warning": "bold yellow",
    "error": "bold red",
    "success": "bold green",
    "question": "bold magenta",
    "answer": "white",
})

console = Console(theme=FINSIGHT_THEME)
logger = logging.getLogger("finsight")


def _setup_logging(verbose: bool = False) -> None:
    """Configure structured logging with Rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(
            console=console,
            rich_tracebacks=True,
            show_path=False,
        )],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("pinecone").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)


def _validate_configuration() -> None:
    """Validate that Pinecone and at least one LLM provider are configured."""
    missing: list[str] = []

    if not settings.has_pinecone_config():
        missing.append("  • PINECONE_API_KEY — https://app.pinecone.io")

    if not (settings.has_groq_key() or settings.has_google_key() or settings.has_cohere_key()):
        missing.append(
            "  • At least one LLM API key (GROQ_API_KEY, GOOGLE_API_KEY, or COHERE_API_KEY)"
        )

    if missing:
        console.print("\n[error]Missing required configuration:[/error]")
        for item in missing:
            console.print(f"[warning]{item}[/warning]")
        console.print(
            f"\n[info]Expected .env location: {settings.project_root / '.env'}[/info]\n"
        )
        sys.exit(1)


def _init_llm():
    """Initialize primary and small LLMs with 3-tier waterfall fallback."""
    from finsight.utils.llm_provider import get_llm_with_fallback

    primary_llm = get_llm_with_fallback()
    small_llm = get_llm_with_fallback(
        use_small_model=True,
        max_tokens=settings.small_llm_max_tokens,
    )
    logger.info("LLM providers initialized with configured fallback chain.")
    return primary_llm, small_llm


def _init_retriever(namespace: str):
    """Verify Pinecone configuration and initialize the retriever."""
    from finsight.rag.retriever import HybridRetriever

    if not settings.has_pinecone_config():
        raise ValueError("PINECONE_API_KEY is not configured.")

    logger.info(
        "Retriever configured for Pinecone index '%s' (default namespace '%s').",
        settings.pinecone_index_name,
        namespace,
    )
    return HybridRetriever(documents=[], k=60)


def _init_agent(retriever, primary_llm, small_llm):
    """Build the LangGraph agentic RAG pipeline."""
    from finsight.agents.graph import build_rag_agent

    agent = build_rag_agent(
        retriever=retriever,
        llm=primary_llm,
        small_llm=small_llm,
        max_retries=3,
    )
    logger.info("LangGraph agent compiled successfully.")
    return agent


def _extract_interrupt_payload(state) -> str | None:
    """Return the first interrupt message if the graph is paused."""
    if not getattr(state, "next", None):
        return None
    interrupts = [t.interrupts for t in state.tasks if t.interrupts]
    if interrupts and interrupts[0]:
        return str(interrupts[0][0].value)
    return "Should I search the web to find this information?"


def _run_query(agent, question: str, thread_id: str, namespace: str) -> str:
    """Run a single query through the agent pipeline, handling HITL interrupts."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "question": question,
        "session_id": namespace,
        "max_retries": 3,
        "chat_history": [HumanMessage(content=question)],
    }

    with console.status("[info]Thinking...[/info]", spinner="dots"):
        result = agent.invoke(initial_state, config=config)

    state = agent.get_state(config)
    interrupt_message = _extract_interrupt_payload(state)
    while interrupt_message is not None:
        console.print()
        console.print(Panel(Markdown(interrupt_message), title="Web Search Confirmation", border_style="yellow"))
        answer = Prompt.ask("[warning]Proceed with web search?[/warning]", choices=["y", "n"], default="n")
        proceed = answer.lower() == "y"
        with console.status("[info]Searching and analyzing...[/info]", spinner="dots"):
            result = agent.invoke(Command(resume=proceed), config=config)
        state = agent.get_state(config)
        interrupt_message = _extract_interrupt_payload(state)

    return result.get("generation", "No answer generated.")


def _interactive_loop(agent, namespace: str) -> None:
    """Run the interactive Q&A loop."""
    thread_id = str(uuid.uuid4())
    active_namespace = namespace

    console.print(
        f"\n[info]Active Pinecone namespace: '{active_namespace}'. "
        "Commands: /quit, /new (new conversation), /help[/info]\n"
    )

    while True:
        try:
            question = Prompt.ask("[question]Ask FinSight[/question]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[info]Goodbye![/info]")
            break

        question = question.strip()
        if not question:
            continue

        if question.lower() in ("/quit", "/exit", "/q"):
            console.print("[info]Goodbye![/info]")
            break

        if question.lower() in ("/new", "/reset"):
            thread_id = str(uuid.uuid4())
            console.print("[success]Started new conversation.[/success]\n")
            continue

        if question.lower() in ("/help", "/?"):
            console.print(Panel(
                "[info]Commands:[/info]\n"
                "  /quit  — Exit FinSight\n"
                "  /new   — Start a new conversation\n"
                "  /help  — Show this help\n\n"
                "[info]Example questions:[/info]\n"
                "  • What was Apple's total revenue in fiscal year 2024?\n"
                "  • Compare Tesla and Google's net income growth\n"
                "  • What is Apple's current ratio vs quick ratio?\n"
                "  • Explain how interest rate cuts affect growth stocks",
                title="FinSight Help",
                border_style="cyan",
            ))
            continue

        try:
            answer = _run_query(agent, question, thread_id, active_namespace)
            console.print()
            console.print(Panel(
                Markdown(answer),
                title="FinSight Answer",
                border_style="green",
                padding=(1, 2),
            ))
            console.print()
        except KeyboardInterrupt:
            console.print("\n[warning]Query cancelled.[/warning]\n")
        except Exception as exc:
            logger.exception("Error processing query.")
            console.print(f"\n[error]Error: {exc}[/error]\n")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="FinSight — Agentic RAG for Financial Research & SEC Intelligence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m finsight.main\n"
            "  python -m finsight.main --namespace sec_filings --verbose\n"
        ),
    )
    parser.add_argument(
        "--namespace",
        default=settings.default_corpus_namespace,
        help=f"Pinecone namespace to query (default: {settings.default_corpus_namespace})",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point for the FinSight CLI."""
    args = parse_args()

    _setup_logging(verbose=args.verbose)
    console.print(BANNER, style="bold cyan")

    console.print("[info]Loading configuration...[/info]")
    _validate_configuration()
    console.print("[success]Configuration loaded[/success]")

    console.print("[info]Initializing LLM providers...[/info]")
    primary_llm, small_llm = _init_llm()
    console.print("[success]LLM providers ready[/success]")

    console.print("[info]Connecting to Pinecone retriever...[/info]")
    retriever = _init_retriever(args.namespace)
    console.print("[success]Retriever ready[/success]")

    console.print("[info]Compiling LangGraph agent...[/info]")
    agent = _init_agent(retriever, primary_llm, small_llm)
    console.print("[success]Agent compiled and ready[/success]")

    _interactive_loop(agent, args.namespace)


if __name__ == "__main__":
    main()
