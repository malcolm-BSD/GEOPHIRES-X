"""Policy for authored model inputs, shared by EGRET and the model readers."""

from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

REMOTE_INPUT_SETTING = "EGRET_ALLOW_REMOTE_PARAMETER_URLS"
INPUT_ROOT_SETTING = "EGRET_MODEL_INPUT_ROOT"
_URI = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)


def remote_inputs_allowed() -> bool:
    # Standalone GEOPHIRES and HIP runs historically allow remote sources.
    return os.environ.get(REMOTE_INPUT_SETTING, "true").lower() in {"1", "true", "yes"}


def is_remote_input_source(value: str) -> bool:
    """Recognize a remote reference using the same path expansion as the model readers."""
    candidate = os.path.expandvars(os.path.expanduser(value.strip())).replace("\\", "/")
    candidate = candidate.translate(str.maketrans("", "", "\t\r\n"))
    if candidate.lower().startswith("file://"):
        # An absolute local file URI has one slash after its scheme delimiter.
        candidate = candidate[7:]
        return not candidate.startswith("/") or candidate.startswith("//")
    return candidate.startswith("//") or bool(_URI.match(candidate))


def check_input_source(value: object, name: str = "parameter", *, allow_remote: bool | None = None) -> None:
    """Reject remote references before probing a path or opening a URL."""
    if allow_remote is None:
        allow_remote = remote_inputs_allowed()
    if not allow_remote and isinstance(value, str) and is_remote_input_source(value):
        raise ValueError(f"Remote URL input is disabled for {name}; upload the source file to EGRET instead")


def input_file_path(value: str | Path) -> Path:
    """Resolve authored files inside the simulation directory before any read.

    Standalone clients retain historical behavior. EGRET sets a separate root
    for each deterministic run and Monte Carlo sample. The model can change cwd
    without changing the allowed input directory.
    """
    check_input_source(str(value))
    root_value = os.environ.get(INPUT_ROOT_SETTING)
    if root_value is None:
        return Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not root_value:
        raise ValueError("A simulation input directory is required")
    root = Path(root_value).resolve(strict=True)
    source = str(value).strip()
    # Reject foreign drive syntax, UNC and URI on both operating systems. Host
    # variables stay literal; no host path or private value enters the error.
    windows_drive = PureWindowsPath(source).drive
    if (not source or "\x00" in source or source.startswith(("~", "//", "\\\\"))
            or (windows_drive and os.name != "nt")
            or (urlsplit(source).scheme and not windows_drive)):
        raise ValueError("Model input files must be uploaded with this simulation")
    path = (root / source).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Model input files must be uploaded with this simulation")
    return path


def input_file_source(value: str | Path) -> str | Path:
    """Preserve standalone reader inputs and resolve hosted files against the simulation root."""
    if INPUT_ROOT_SETTING in os.environ:
        return input_file_path(value)
    check_input_source(str(value))
    return value
