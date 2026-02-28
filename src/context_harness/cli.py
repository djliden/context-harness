from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from context_harness import __version__
from context_harness.adapters.litellm_adapter import LiteLLMAdapter
from context_harness.core.context import Assembler
from context_harness.core.events import EventLog, EventType, Event
from context_harness.core.session import SessionState
from context_harness.loop import ChatLoop
from context_harness.tools.base import ToolResult
from context_harness.tools.bash import BashTool
from context_harness.tools.web_fetch import WebFetchTool
from context_harness.tools.web_search import WebSearchTool
from context_harness.tracing.logger import TraceLogger

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="context-harness",
        description="Context Harness v0 - a minimal agent harness with tool calling, event logging, and a rich CLI.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini/gemini-3-flash-preview",
        help="Model to use (default: gemini/gemini-3-flash-preview)",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="",
        help="Initial system prompt",
    )
    return parser.parse_args()


def print_header(session: SessionState) -> None:
    """Print the session header."""
    header = f"context-harness v{__version__} | session {session.session_id} | {session.model}"
    console.print()
    console.print(header, style="bold cyan")
    console.print(Text("\u2501" * len(header), style="cyan"))
    console.print()


def handle_events(event_log: EventLog) -> None:
    """Display full event log as a table."""
    table = Table(title="Event Log", show_lines=True)
    table.add_column("Timestamp", style="dim", width=12)
    table.add_column("Type", style="bold", width=20)
    table.add_column("Content", max_width=60)

    for event in event_log.query():
        ts = event.timestamp.strftime("%H:%M:%S")
        content_preview = str(event.content)
        if len(content_preview) > 100:
            content_preview = content_preview[:100] + "..."
        table.add_row(ts, event.type.value, content_preview)

    console.print(table)


def handle_usage(event_log: EventLog) -> None:
    """Display cumulative usage summary."""
    usage_events = event_log.query(event_type=EventType.USAGE)
    if not usage_events:
        console.print("[dim]No usage data yet.[/dim]")
        return

    total_prompt = 0
    total_completion = 0
    total_tokens = 0
    total_cost = 0.0
    total_latency = 0.0
    total_cached = 0
    call_count = len(usage_events)

    for event in usage_events:
        data = event.content
        total_prompt += data.get("prompt_tokens", 0)
        total_completion += data.get("completion_tokens", 0)
        total_tokens += data.get("total_tokens", 0)
        total_cost += data.get("cost", 0.0) or 0.0
        total_latency += data.get("latency_ms", 0.0)
        total_cached += data.get("cached_tokens", 0)

    table = Table(title="Usage Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Model calls", str(call_count))
    table.add_row("Prompt tokens", f"{total_prompt:,}")
    table.add_row("Completion tokens", f"{total_completion:,}")
    table.add_row("Total tokens", f"{total_tokens:,}")
    table.add_row("Cached tokens", f"{total_cached:,}")
    table.add_row("Total cost", f"${total_cost:.6f}")
    table.add_row("Total latency", f"{total_latency:.0f}ms")
    table.add_row("Avg latency", f"{total_latency / call_count:.0f}ms" if call_count else "N/A")

    console.print(table)


def handle_system(event_log: EventLog, session: SessionState, text: str) -> None:
    """Set or update the system prompt."""
    session.system_prompt = text
    event_log.append(
        Event(
            type=EventType.SYSTEM_PROMPT_SET,
            content=text,
            session_id=session.session_id,
        )
    )
    console.print(f"[green]System prompt set:[/green] {text[:80]}{'...' if len(text) > 80 else ''}")


def handle_session(session: SessionState) -> None:
    """Display session info."""
    table = Table(title="Session Info")
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("Session ID", session.session_id)
    table.add_row("Model", session.model)
    table.add_row("Turn count", str(session.turn_count))
    table.add_row("Created at", session.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    table.add_row(
        "System prompt",
        session.system_prompt[:80] + "..." if len(session.system_prompt) > 80 else session.system_prompt or "[dim]none[/dim]",
    )

    console.print(table)


def handle_dump(event_log: EventLog, session: SessionState) -> None:
    """Export event log to JSON file."""
    filename = f"session_{session.session_id}.json"
    data = {
        "session_id": session.session_id,
        "model": session.model,
        "turn_count": session.turn_count,
        "created_at": session.created_at.isoformat(),
        "events": event_log.to_dict(),
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=2, default=str)
    console.print(f"[green]Event log exported to:[/green] {filename}")


def handle_help() -> None:
    """Display help for slash commands."""
    table = Table(title="Commands")
    table.add_column("Command", style="bold cyan")
    table.add_column("Description")

    table.add_row("/events", "Full event log table")
    table.add_row("/usage", "Cumulative token/cost/latency summary")
    table.add_row("/system <text>", "Set or update the system prompt")
    table.add_row("/session", "Session info: id, model, turn count, system prompt")
    table.add_row("/dump", "Export event log to JSON file")
    table.add_row("/help", "Show this help message")
    table.add_row("/quit", "Exit with session summary")

    console.print(table)


def print_session_summary(session: SessionState, event_log: EventLog) -> None:
    """Print a summary before exiting."""
    console.print()
    console.print("[bold]Session Summary[/bold]")
    console.print(f"  Session: {session.session_id}")
    console.print(f"  Model: {session.model}")
    console.print(f"  Turns: {session.turn_count}")
    console.print(f"  Events: {len(event_log)}")

    # Show usage if available
    usage_events = event_log.query(event_type=EventType.USAGE)
    if usage_events:
        total_tokens = sum(e.content.get("total_tokens", 0) for e in usage_events)
        total_cost = sum(e.content.get("cost", 0.0) or 0.0 for e in usage_events)
        console.print(f"  Total tokens: {total_tokens:,}")
        console.print(f"  Total cost: ${total_cost:.6f}")

    console.print()


def make_tool_call_callback(console: Console):
    """Create a callback for displaying tool calls inline."""

    def on_tool_call(tool_name: str, arguments: dict) -> None:
        args_preview = str(arguments)
        if len(args_preview) > 120:
            args_preview = args_preview[:120] + "..."
        console.print(f"  [bold yellow][tool: {tool_name}][/bold yellow] {args_preview}")

    return on_tool_call


def make_tool_result_callback(console: Console):
    """Create a callback for displaying tool results inline."""

    def on_tool_result(tool_name: str, result: ToolResult) -> None:
        output = result.output
        if len(output) > 200:
            output = output[:200] + "..."
        if result.success:
            console.print(f"  [dim]{output}[/dim]")
        else:
            console.print(f"  [red]{output}[/red]")
            if result.error:
                console.print(f"  [red]error: {result.error}[/red]")

    return on_tool_result


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for the CLI."""
    # Initialize components
    session = SessionState(
        model=args.model,
        system_prompt=args.system_prompt,
    )
    adapter = LiteLLMAdapter(model=args.model)
    assembler = Assembler()
    tracer = TraceLogger()
    tools = [BashTool(), WebSearchTool(), WebFetchTool()]

    chat_loop = ChatLoop(
        adapter=adapter,
        assembler=assembler,
        session=session,
        tracer=tracer,
        tools=tools,
        on_tool_call=make_tool_call_callback(console),
        on_tool_result=make_tool_result_callback(console),
    )

    # Log session start
    chat_loop.event_log.append(
        Event(
            type=EventType.SESSION_START,
            content={"model": args.model, "system_prompt": args.system_prompt},
            session_id=session.session_id,
        )
    )

    if args.system_prompt:
        chat_loop.event_log.append(
            Event(
                type=EventType.SYSTEM_PROMPT_SET,
                content=args.system_prompt,
                session_id=session.session_id,
            )
        )

    print_header(session)
    handle_help()
    console.print()

    # Main loop
    while True:
        try:
            user_input = (await asyncio.to_thread(input, "you: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print_session_summary(session, chat_loop.event_log)
            break

        if not user_input:
            continue

        # Handle slash commands
        if user_input.startswith("/"):
            parts = user_input.split(None, 1)
            command = parts[0].lower()
            command_arg = parts[1] if len(parts) > 1 else ""

            if command == "/events":
                handle_events(chat_loop.event_log)
            elif command == "/usage":
                handle_usage(chat_loop.event_log)
            elif command == "/system":
                if command_arg:
                    handle_system(chat_loop.event_log, session, command_arg)
                else:
                    console.print("[red]Usage: /system <prompt text>[/red]")
            elif command == "/session":
                handle_session(session)
            elif command == "/dump":
                handle_dump(chat_loop.event_log, session)
            elif command == "/help":
                handle_help()
            elif command == "/quit":
                print_session_summary(session, chat_loop.event_log)
                break
            else:
                console.print(f"[red]Unknown command: {command}. Type /help for available commands.[/red]")
            continue

        # Regular chat input
        try:
            buffer = ""

            with Live(console=console, refresh_per_second=15, transient=True) as live:
                def on_token_live(token: str):
                    nonlocal buffer
                    buffer += token
                    live.update(Markdown(f"**A:** {buffer}"))

                chat_loop.on_token = on_token_live
                response = await chat_loop.step(user_input)

            console.print()
            console.print(f"[bold green]A:[/bold green] {response}")
            console.print()
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            console.print()
        finally:
            chat_loop.on_token = None


def main() -> None:
    """Synchronous entry point for the CLI."""
    # Load environment variables from .env file
    load_dotenv()

    args = parse_args()
    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted.[/dim]")
        sys.exit(0)
