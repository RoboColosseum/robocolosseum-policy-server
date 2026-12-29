"""Keep this station's config files as they are for as long as a program uses them.

A station can fetch its Client and Policy Server configs with colosseum-sync (robocolosseum-key-server). Its `launch` command
holds a lock that keeps updates out, and first undoes an update that a power cut left half done.
"""
import os
import sys
from pathlib import Path

SYNC = Path.home() / ".local/bin/colosseum-sync"
HELD = "COLOSSEUM_CONFIGS_HELD_BY"


def hold_configs() -> None:
    """Start this program again through `colosseum-sync launch`. Call it before reading a config. It does nothing on a station
    without config sync, or when this process already came through it. Programs started from here hold the lock themselves."""
    if os.environ.pop(HELD, "") == str(os.getpid()) or not os.access(SYNC, os.X_OK):
        return
    if "\ndef launch(" not in SYNC.read_text(encoding="utf-8", errors="replace"):
        print("WARNING: this station's colosseum-sync is too old to keep configs from changing while this runs. Install it again.",
              file=sys.stderr, flush=True)
        return
    sys.stdout.flush()
    os.environ[HELD] = str(os.getpid())  # becoming another program keeps the process ID
    os.execv(SYNC, [str(SYNC), "launch", sys.executable, *sys.orig_argv[1:]])
