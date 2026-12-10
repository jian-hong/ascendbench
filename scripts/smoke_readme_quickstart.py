#!/usr/bin/env python3
"""Run the README 60-second quickstart bash fence exactly as written.

Skips ``git clone``, ``cd``, and virtualenv lines because CI (and this check)
already runs inside a clone of the repository with Python available.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
HEADING = "## 60-second quickstart"


def extract_quickstart_commands(readme_text: str) -> list[str]:
    """Return non-comment bash lines from the first fenced block after the heading."""
    heading_idx = readme_text.find(HEADING)
    if heading_idx < 0:
        raise SystemExit(f"README is missing heading {HEADING!r}")
    fence_start = readme_text.find("```bash", heading_idx)
    if fence_start < 0:
        raise SystemExit("README quickstart is missing a ```bash fence.")
    fence_end = readme_text.find("```", fence_start + len("```bash"))
    if fence_end < 0:
        raise SystemExit("README quickstart bash fence is not closed.")
    block = readme_text[fence_start + len("```bash") : fence_end]
    commands: list[str] = []
    skip_prefixes = ("git clone", "cd ", "python3 -m venv", "source ", "python -m venv")
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(skip_prefixes):
            continue
        commands.append(line)
    if not commands:
        raise SystemExit("README quickstart fence contained no runnable commands.")
    return commands


_SHELL_META = (";", "|", "&", "`", "$(", "\n", ">", "<")
_ALLOWED_BINARIES = {"python3", "python", "pip", "ascendbench"}


def command_to_argv(line: str) -> list[str]:
    """Parse a README command into argv without invoking a shell."""
    if any(token in line for token in _SHELL_META):
        raise SystemExit(f"Quickstart command uses shell metacharacters: {line}")
    argv = shlex.split(line, posix=True)
    if not argv:
        raise SystemExit(f"Quickstart command parsed to an empty argv: {line}")
    if argv[0] not in _ALLOWED_BINARIES:
        raise SystemExit(
            f"Quickstart command binary {argv[0]!r} is not in the allowlist "
            f"{sorted(_ALLOWED_BINARIES)}."
        )
    return argv


def main() -> int:
    commands = extract_quickstart_commands(README.read_text(encoding="utf-8"))
    print("README quickstart commands:")
    for cmd in commands:
        print(f"  $ {cmd}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for cmd in commands:
        print(f"\n-- running: {cmd}")
        completed = subprocess.run(
            command_to_argv(cmd),
            cwd=REPO_ROOT,
            env=env,
            check=False,
            shell=False,
        )
        if completed.returncode != 0:
            print(
                f"Quickstart command failed with exit {completed.returncode}: {cmd}",
                file=sys.stderr,
            )
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
