"""Every program that reads this station's configs holds them, however it was started."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
# Like the real one: `launch` becomes the program it is given.
SYNC = """#!{python}
import json, os, sys
def launch(program):
    with open(os.environ["HOME"] + "/launched", "a") as out:
        out.write(json.dumps([os.getpid(), *program]) + "\\n")
    if os.environ.get("REFUSE"):
        sys.exit("the config files may not fit together")
    os.execvp(program[0], program)
assert sys.argv[1] == "launch"
launch(sys.argv[2:])
"""
PROGRAMS = [
    ["-m", "colosseum_policy_server.local_server", "--config", "no such config.yaml"],
    ["-m", "colosseum_policy_server.remote_runtime", "--config", "no such config.yaml", "--model", "m", "--router", "ws://x", "--policy-id", "p"],
]


def run(home, arguments, sync=SYNC, **env):
    """Start a program with a config that does not exist, so that it stops as soon as it reads it."""
    if sync:
        path = home / ".local/bin/colosseum-sync"
        path.parent.mkdir(parents=True)
        path.write_text(sync.replace("{python}", sys.executable))
        path.chmod(0o755)
    done = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
                          env={"PATH": os.environ["PATH"], "HOME": str(home), "PYTHONPATH": str(ROOT / "src"), "COLOSSEUM_POLICY_TOKEN": "made up", **env})
    launched = home / "launched"
    return done, [json.loads(line) for line in launched.read_text().splitlines()] if launched.exists() else []


@pytest.mark.parametrize("arguments", PROGRAMS, ids=lambda a: a[1] if a[0] == "-m" else a[0])
def test_goes_through_config_sync_once_before_reading_the_config(tmp_path, arguments):
    done, launched = run(tmp_path, arguments)
    assert [program for _, *program in launched] == [[sys.executable, *arguments]]
    assert done.returncode == 1 and "FileNotFoundError" in done.stderr and "no such config.yaml" in done.stderr


@pytest.mark.parametrize("arguments", PROGRAMS, ids=lambda a: a[1] if a[0] == "-m" else a[0])
def test_reads_no_config_when_config_sync_refuses(tmp_path, arguments):
    done, launched = run(tmp_path, arguments, REFUSE="1")
    assert len(launched) == 1 and done.returncode == 1
    assert "may not fit together" in done.stderr and "FileNotFoundError" not in done.stderr


def test_runs_as_before_without_config_sync(tmp_path):
    done, launched = run(tmp_path, PROGRAMS[0], "")
    assert not launched and "FileNotFoundError" in done.stderr


@pytest.mark.parametrize("sync", ["", "#!/no/such/python\n", "#!/bin/sh\necho launch is unknown >&2; exit 2\n"], ids=["gone", "broken", "too old"])
def test_reads_no_config_when_config_sync_is_installed_but_its_command_does_not_work(tmp_path, sync):
    (tmp_path / ".config/colosseum").mkdir(parents=True)
    (tmp_path / ".config/colosseum/sync.json").write_text("{}")
    done, launched = run(tmp_path, PROGRAMS[0], sync)
    assert not launched and done.returncode != 0 and "no such config.yaml" not in done.stderr
    assert sync or "Install config sync again" in done.stderr


def test_a_program_started_by_another_one_holds_the_configs_itself(tmp_path):
    """The process ID tells them apart. The lock is not inherited: Python closes files it does not know in a child."""
    code = ("import subprocess, sys; from colosseum_policy_server.config_lock import hold_configs; hold_configs();"
            "sys.exit(subprocess.run([sys.executable, *sys.argv[1:]]).returncode)")
    done, launched = run(tmp_path, ["-c", code, *PROGRAMS[0]])
    assert len(launched) == 2 and launched[0][0] != launched[1][0] and "FileNotFoundError" in done.stderr
