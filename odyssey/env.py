"""Minimal `.env` loading.

Deliberately not a dependency. The only thing that ever needs to live in this
project's `.env` is an API key and a few scalar overrides, and that subset of
the format is a dozen lines of parsing — not worth pulling `python-dotenv` in
for.

Supported: `KEY=value`, `export KEY=value`, `#` comments, blank lines, and
single or double quoted values. Not supported: multi-line values, variable
interpolation, escape sequences. If you need those, install `python-dotenv`
and call it instead — nothing else here depends on this module.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

ENV_FILENAME = ".env"


def parse_env(text: str) -> dict[str, str]:
    """Parse `.env` text into a mapping. Malformed lines are skipped."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key:
            continue
        value = value.strip()

        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            # Quoted: take it literally, trailing '#' included.
            value = value[1:-1]
        else:
            # Unquoted: an inline comment ends the value. Keys never contain
            # spaces, so requiring whitespace before '#' is safe.
            marker = value.find(" #")
            if marker != -1:
                value = value[:marker].rstrip()
        values[key] = value
    return values


def find_env_file(start: Path | None = None) -> Path | None:
    """Look for a `.env` in `start` and its parents, plus the project root."""
    candidates: list[Path] = []
    here = (start or Path.cwd()).resolve()
    candidates.extend([here, *here.parents][:4])
    # Also the repo root, so `odyssey` works when run from a subdirectory.
    candidates.append(Path(__file__).resolve().parent.parent)

    seen: set[Path] = set()
    for directory in candidates:
        if directory in seen:
            continue
        seen.add(directory)
        candidate = directory / ENV_FILENAME
        if candidate.is_file():
            return candidate
    return None


def load_env(path: Path | None = None, *, override: bool = False) -> Path | None:
    """Load a `.env` into `os.environ`. Returns the file used, if any.

    Real environment variables win by default: an `.env` is a convenience for
    local runs, not something that should quietly override a key you exported
    on purpose or set in CI.
    """
    env_path = path or find_env_file()
    if env_path is None or not env_path.is_file():
        return None

    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError as exc:
        log.warning("could not read %s: %s", env_path, exc)
        return None

    applied = 0
    for key, value in parse_env(text).items():
        if override or key not in os.environ:
            os.environ[key] = value
            applied += 1

    log.debug("loaded %d value(s) from %s", applied, env_path)
    return env_path
