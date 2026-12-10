"""Interactive loop for Trail REPL using prompt_toolkit."""
from __future__ import annotations

import html
import re
import sys
from collections.abc import Iterable, Iterator
from importlib.metadata import version as _pkg_version
from pathlib import Path

from trail.repl.format import truncate_table
from trail.repl.session import ReplSession

try:
    _VERSION = _pkg_version("trail-lang")
except Exception:  # no installed dist metadata (e.g. running from a source checkout)
    _VERSION = "dev"


def show_error(message: str) -> None:
    """Display an error message.

    The message is HTML-escaped: error text can contain raw < / > (e.g. polars error lines) and
    prompt_toolkit's HTML formatter crashes on unescaped angle brackets (ExpatError -> REPL exit 1).
    """
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.shortcuts import print_formatted_text
    print_formatted_text(HTML(f"  <red>Error: {html.escape(message)}</red>"))


_STRING = re.compile(r'"[^"]*"')
_QUIT = ("quit", "exit", "q")


def _complete(text: str) -> bool:
    """Whether `text` is a whole statement, i.e. every block it opened has closed.

    String literals are blanked first so a brace inside one does not open a block.
    """
    bare = _STRING.sub("", text)
    return bare.count("{") <= bare.count("}")


def _statements(lines: Iterable[str]) -> Iterator[str]:
    """Group input lines into complete statements.

    One Enter is one line, but a `model`/`universe` body spans several, so a line that
    leaves a block open continues until the block closes. An unterminated block at
    end of input is still yielded, so the parser reports it instead of it vanishing.
    """
    pending: list[str] = []
    for line in lines:
        pending.append(line)
        text = "\n".join(pending)
        if _complete(text):
            pending.clear()
            if text.strip():
                yield text
    rest = "\n".join(pending)
    if rest.strip():
        yield rest


def _run_piped(session: ReplSession) -> None:
    """Execute statements read from a non-TTY stdin, with plain (unstyled) output.

    prompt_toolkit requires a terminal, so `trail repl < script.trail` and `| trail repl`
    would otherwise abort. Same statements, same results - no prompt, no history.
    """
    for text in _statements(line.rstrip("\n") for line in sys.stdin):
        if text.strip() in _QUIT:
            break
        result = session.process_input(text)
        if result.is_error:
            print(f"  Error: {result.message}")
        elif result.is_result and result.value is not None:
            df = result.value
            print(f"  ({len(df)} rows × {len(df.columns)} cols)")
            print(truncate_table(df))


def run_repl(session: ReplSession) -> None:
    """Run the interactive REPL loop.

    Features:
    - Tab completion (fields, functions, keywords, user-defined names)
    - Syntax highlighting
    - Multi-line input support
    - History
    - Formatted output with truncation
    - Meta-commands: ? (catalog), ?fields, ?functions, ?sources, ?<target>
    """
    if not sys.stdin.isatty():
        _run_piped(session)
        return

    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        from prompt_toolkit.completion import ThreadedCompleter
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.shortcuts import print_formatted_text
        from prompt_toolkit.styles import Style
    except ImportError:
        print("prompt_toolkit is required for the REPL.", file=sys.stderr)
        print("Install it with: pip install prompt_toolkit", file=sys.stderr)
        sys.exit(1)

    # ── Completions ─────────────────────────────────────────────────
    from trail.repl.completer import TrailCompleter

    # ── Style ────────────────────────────────────────────────────────
    style = Style.from_dict({
        "prompt": "ansibrightblue bold",
        "continuation": "ansigreen",
        "search": "ansiyellow bold",
    })

    # ── Prompt template ─────────────────────────────────────────────
    pending: list[str] = []

    def prompt() -> str:
        """Build the prompt string: a continuation marker while a block is still open."""
        return "  ...> " if pending else "trail> "

    completer = TrailCompleter(session)

    # ── Key bindings ─────────────────────────────────────────────────
    bindings = KeyBindings()

    @bindings.add("tab")
    def event(event):  # noqa: ANN001
        """Handle tab: complete or insert whitespace."""
        buffer = event.current_buffer
        if buffer.complete_state:
            buffer.complete_next()
        else:
            buffer.insert_text("    ")

    # ── Print helpers ───────────────────────────────────────────────
    def show_result(df) -> None:  # noqa: ANN001
        """Display a DataFrame result."""
        if df is None:
            print_formatted_text(HTML("  <gray>(no output)</gray>"))
            return
        print_formatted_text(HTML(f"  <gray>({len(df)} rows × {len(df.columns)} cols)</gray>"))
        table = truncate_table(df)
        print_formatted_text(table)

    # ── Main loop ───────────────────────────────────────────────────
    # prompt_toolkit 3.x: the prompt template is `message` (a callable is allowed);
    # there is no `prompt=` kwarg and no `search_prompt` parameter.
    session_obj = PromptSession(
        message=prompt,
        style=style,
        completer=ThreadedCompleter(completer),
        auto_suggest=AutoSuggestFromHistory(),
        key_bindings=bindings,
        history=FileHistory(str(Path.home() / ".trail_history")),
    )

    print()
    print_formatted_text(HTML(
        f"  <cyan>Trail REPL v{_VERSION}</cyan>"
    ))
    print_formatted_text(HTML(
        "  <gray>Expression language for financial indicators.</gray>"
    ))
    # The hint names fields THIS session can resolve: the installed vocabulary is a superset
    # of what any one config serves, so a fixed example misleads every config-backed session.
    example = session.example_fields()
    ns = example[0].split(".", 1)[0] if example else "fields"
    if len(example) == 2:
        a, b = example
        print_formatted_text(HTML(f"  <gray>Try: {a} / {b}</gray>"))
        print_formatted_text(HTML(f"  <gray>Or:  ratio = {a} / {b}</gray>"))
    print_formatted_text(HTML(f"  <gray>Help:  ?  ?fields  ?functions  ?sources  ?{ns}</gray>"))
    print_formatted_text(HTML("  <gray>Quit:  Ctrl-D or Ctrl-C twice</gray>"))
    print()

    while True:
        try:
            line = session_obj.prompt()
        except (KeyboardInterrupt, EOFError):
            if pending:  # abandon the half-typed block, keep the session
                pending.clear()
                print()
                continue
            print()  # newline before prompt
            break

        # Group lines into statements: a `model`/`universe` body spans several lines.
        pending.append(line)
        text = "\n".join(pending)
        if not _complete(text):
            continue
        pending.clear()

        if not text.strip():
            continue

        # Handle exit commands
        if text.strip() in _QUIT:
            print_formatted_text(HTML("  <gray>Bye.</gray>"))
            break

        # Process input through the session
        result = session.process_input(text)

        if result.is_error:
            show_error(result.message)
        elif result.is_result:
            show_result(result.value)
