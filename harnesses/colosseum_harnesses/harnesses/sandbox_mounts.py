"""Bubblewrap mounts shared by the harnesses that run code in a sandbox.

The sandboxed process sees the system libraries and this Python environment
read-only, at the paths the interpreter expects, and nothing else unless the
caller adds it.
"""

from __future__ import annotations

import os
import sys


def python_mounts() -> list[str]:
    """Bind the environment and its interpreter at every path the sandboxed process uses."""
    paths: dict[str, str] = {}
    for prefix in (sys.prefix, sys.base_prefix):
        paths[prefix] = os.path.realpath(prefix)
        paths[os.path.realpath(prefix)] = os.path.realpath(prefix)
    # The environment's python is a symlink whose text may name the
    # interpreter through another path than the resolved one.
    link = sys.executable
    while os.path.islink(link):
        target = os.readlink(link)
        link = target if os.path.isabs(target) else os.path.join(os.path.dirname(link), target)
        prefix = os.path.dirname(os.path.dirname(link))
        paths[prefix] = os.path.realpath(prefix)
    args: list[str] = []
    for shown, real in sorted(paths.items()):
        args += ["--ro-bind", real, shown]
    return args


def system_mounts() -> list[str]:
    """Bind /usr and the usual top-level links to it, plus the dynamic loader's files."""
    args = ["--ro-bind", "/usr", "/usr"]
    for name in ("/bin", "/lib", "/lib64", "/sbin"):
        if os.path.islink(name):
            args += ["--symlink", os.readlink(name), name]
        elif os.path.isdir(name):
            args += ["--ro-bind", name, name]
    for path in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime"):
        args += ["--ro-bind-try", path, path]
    return args
