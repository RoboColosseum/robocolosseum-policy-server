"""Where API keys come from.

In harness-bench a key was read from its environment variable or from a file
in that repository's ``api_key/`` directory. Here the key always comes from the
Robot Client: the Policy Server receives it with each session's preparation
and hands it to the harness worker, which passes it to the adapter as ``env``.
The host's own keys are never used, so this keeps the adapters' call
(``environment_with_keys(env)``) and drops the file fallback.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def environment_with_keys(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """A copy of ``environ`` (the process environment when omitted). No key file is read."""
    return dict(os.environ if environ is None else environ)
