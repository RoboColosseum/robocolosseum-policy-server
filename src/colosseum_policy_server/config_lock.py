"""Keep this station's config files as they are for as long as a program uses them.

A station can fetch its Client and Policy Server configs with colosseum-sync (robocolosseum-key-server). Its `launch` command
holds a lock that keeps updates out, and first undoes an update that a power cut left half done. The settings file says that config
sync is installed: its timer can change the files even when that command is gone, so nothing starts without it.
"""
import os
import sys
from pathlib import Path

SYNC = Path.home() / ".local/bin/colosseum-sync"
SETTINGS = Path.home() / ".config/colosseum/sync.json"
HELD = "COLOSSEUM_CONFIGS_HELD_BY"
LOCK_VERSION = 2  # `colosseum-sync check` wants at least this: 2 refuses to start when the command is missing


def hold_configs() -> None:
    """Start this program again through `colosseum-sync launch`. Call it before reading a config. It does nothing on a station
    without config sync, or when this process already came through it. Programs started from here hold the lock themselves."""
    if os.environ.pop(HELD, "") == str(os.getpid()):
        return
    if not os.access(SYNC, os.X_OK):
        if SETTINGS.exists():
            sys.exit(f"ERROR: {SYNC} is missing, so the config files could change while this runs. Install config sync again.")
        return
    sys.stdout.flush()
    os.environ[HELD] = str(os.getpid())  # becoming another program keeps the process ID
    os.execv(SYNC, [str(SYNC), "launch", sys.executable, *sys.orig_argv[1:]])
