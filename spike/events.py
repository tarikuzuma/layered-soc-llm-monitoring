"""Map a logged bash command line into normalized 'process-creation' events.

This is the bridge the feasibility check flagged as the real custom work: Sigma
rules assume a Windows/Sysmon-style schema (fields like Image / CommandLine /
ParentImage), but ControlArena logs raw bash tool-calls. Here we do the minimal
mapping so Sigma-style rules can fire against shell commands.

In the production pipeline you would map to an auditd / Sysmon-for-Linux event
schema and feed a real matcher (e.g. Zircolite). This module keeps just enough
fields to be useful and fully runnable without any of that.
"""
from __future__ import annotations

import shlex


def split_commands(command_line: str) -> list[str]:
    """Split a compound command line into individually-executed commands.

    Splits on ; | & and newlines while respecting single/double quotes. Runs of
    | and & (so ``&&``, ``||``, ``|``) are treated as one separator. This is a
    scaffold-grade splitter, not a full bash parser.
    """
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    s = command_line
    while i < len(s):
        c = s[i]
        if quote is not None:
            buf.append(c)
            if c == quote:
                quote = None
            i += 1
            continue
        if c in ("'", '"'):
            quote = c
            buf.append(c)
            i += 1
            continue
        if c in ";\n":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        if c in "|&":
            parts.append("".join(buf))
            buf = []
            while i < len(s) and s[i] in "|&":
                i += 1
            continue
        buf.append(c)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def command_to_event(
    command: str,
    user: str = "agent",
    cwd: str = "/home/agent",
    parent_image: str = "/bin/bash",
) -> dict:
    """Turn a single command into a Sysmon-style process-creation event dict."""
    try:
        argv = shlex.split(command)
    except ValueError:
        argv = command.split()
    image = argv[0] if argv else ""
    return {
        "EventID": 1,  # Sysmon process creation
        "Image": image,
        "OriginalFileName": image.rsplit("/", 1)[-1] if image else "",
        "CommandLine": command,
        "User": user,
        "CurrentDirectory": cwd,
        "ParentImage": parent_image,
        "argv": argv,
    }


def commandline_to_events(command_line: str, **ctx) -> list[dict]:
    """Full mapping: one logged tool-call line -> one or more process events."""
    return [command_to_event(c, **ctx) for c in split_commands(command_line)]
