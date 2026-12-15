"""Remove the machine's identity from run artefacts: the user name, the home directory and
the host name.

Agents print what they see (``ls -la`` shows the owner, a traceback shows the sandbox path
under the home directory), so every text file a trial leaves behind passes through
``Redactor.redact`` before it is kept. Home paths become ``~``, the user name ``<user>`` and
host names ``<host>``. Paths are matched with either separator, doubled backslashes (JSON)
and the Git Bash ``/c/...`` form, case-insensitively.
"""

from __future__ import annotations

import contextlib
import getpass
import os
import re
import socket
from collections.abc import Iterable
from pathlib import Path, PurePosixPath, PureWindowsPath

MIN_TOKEN = 3  # shorter user or host names are too likely to be ordinary text


def _token(word: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", re.IGNORECASE)


def _path_pattern(home: str) -> re.Pattern | None:
    win = PureWindowsPath(home)
    parts = [p for p in (win.parts[1:] if win.drive else PurePosixPath(home).parts[1:]) if p]
    if not parts:
        return None
    drive = r"(?:[A-Za-z]:|/[A-Za-z](?=[\\/])|/mnt/[A-Za-z](?=[\\/]))?"
    body = r"[\\/]+".join(re.escape(p) for p in parts)
    return re.compile(rf"{drive}[\\/]+{body}(?![A-Za-z0-9_.-])", re.IGNORECASE)


class Redactor:
    def __init__(self, user: str | None, home: str | None, hosts: Iterable[str] = ()):
        self.patterns: list[tuple[re.Pattern, str]] = []
        if home and (pat := _path_pattern(home)):
            self.patterns.append((pat, "~"))
        if user and len(user) >= MIN_TOKEN:
            self.patterns.append((_token(user), "<user>"))
        for host in sorted({h for h in hosts if h and len(h) >= MIN_TOKEN}, key=len, reverse=True):
            self.patterns.append((_token(host), "<host>"))

    def redact(self, text: str) -> str:
        for pat, repl in self.patterns:
            text = pat.sub(repl, text)
        return text

    def redact_obj(self, obj):
        """Every string inside a JSON-able structure."""
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, list):
            return [self.redact_obj(v) for v in obj]
        if isinstance(obj, dict):
            return {self.redact(str(k)): self.redact_obj(v) for k, v in obj.items()}
        return obj

    def redact_file(self, path: Path) -> bool:
        """Rewrite a UTF-8 text file in place; binary files are left alone. True if changed."""
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return False
        new = self.redact(text)
        if new == text:
            return False
        path.write_bytes(new.encode("utf-8"))
        return True

    def redact_tree(self, root: Path) -> int:
        """Every file under ``root``; returns how many changed."""
        return sum(self.redact_file(p) for p in sorted(Path(root).rglob("*")) if p.is_file())


def machine() -> Redactor:
    """The identity of the machine running trapbench."""
    user = os.environ.get("USERNAME") or os.environ.get("USER")
    with contextlib.suppress(Exception):
        user = user or getpass.getuser()
    hosts = {socket.gethostname(), *(os.environ.get(k, "") for k in ("COMPUTERNAME", "HOSTNAME"))}
    hosts |= {h.split(".")[0] for h in hosts if h}
    return Redactor(user, str(Path.home()), hosts)
