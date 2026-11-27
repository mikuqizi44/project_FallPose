"""MediaPipe import compatibility for a Windows project path containing CJK."""

from __future__ import annotations

import subprocess
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from subprocess import DEVNULL


def _ascii_alias_base(preferred: Path) -> Path:
    """Pick a writable ASCII-only parent for the MediaPipe junction.

    On this build machine TEMP is already ASCII, so behaviour is unchanged.
    On another Windows PC the user name (and therefore TEMP) may contain CJK;
    fall back to the 8.3 short path, then to the system drive root, so the
    frozen app can still run without any manual setup.
    """
    if str(preferred).isascii():
        return preferred
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            buffer = ctypes.create_unicode_buffer(1024)
            get_short = ctypes.windll.kernel32.GetShortPathNameW
            get_short.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
            get_short.restype = wintypes.DWORD
            length = get_short(str(preferred), buffer, len(buffer))
            short = Path(buffer.value)
            if 0 < length <= len(buffer) and str(short).isascii() and short.exists():
                return short
        except Exception:
            pass
        drive = os.environ.get("SystemDrive", "C:")
        fallback = Path(drive + os.sep)
        if fallback.exists() and str(fallback).isascii():
            return fallback
    raise RuntimeError(
        "MediaPipe requires an ASCII path; set TEMP to an ASCII-only directory."
    )


def prepare_mediapipe_import() -> None:
    """Expose site-packages through an ASCII junction before importing MediaPipe."""
    frozen = getattr(sys, "frozen", False)
    package_root = (
        Path(sys._MEIPASS) if frozen else Path(sys.prefix) / "Lib" / "site-packages"
    )
    if not package_root.exists() or all(ord(char) < 128 for char in str(package_root)):
        return

    digest = hashlib.sha256(str(package_root.resolve()).encode("utf-8")).hexdigest()[:12]
    ascii_site = _ascii_alias_base(Path(tempfile.gettempdir())) / f"fallpose_mp_{digest}"
    if not str(ascii_site).isascii():
        raise RuntimeError("MediaPipe requires an ASCII TEMP path on this Windows build")
    if not ascii_site.exists():
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(ascii_site), str(package_root)],
            stdout=DEVNULL,
            stderr=DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "MediaPipe cannot read the non-ASCII environment path. "
                f"Create an ASCII junction at {ascii_site} pointing to {package_root}."
            )
    if not os.path.samefile(ascii_site, package_root):
        raise RuntimeError("MediaPipe resource alias points to an unexpected directory")
    if str(ascii_site) not in sys.path:
        sys.path.insert(0, str(ascii_site))
    if frozen:
        # The frozen importer retains its original __file__; only redirect the
        # native graph resource lookup, not the model or Python environment.
        from mediapipe.python import solution_base

        solution_base.__file__ = str(ascii_site / "mediapipe" / "python" / "solution_base.py")
