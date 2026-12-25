#!/usr/bin/env bash
# Create harnesses/.venv-uni: the environment the uni-robot-agent harness runs in.
#
# uni-robot-agent is installed from third_party/uni-robot-agent, unmodified,
# with its base dependencies only (the Claude Agent SDK, the Codex SDK and its
# service stack). The clean tool profile needs no simulator, perception or
# action-model extra. The agent session runs under bubblewrap (apt install bubblewrap).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh
git -C .. submodule update --init --depth 1 harnesses/third_party/uni-robot-agent
uv venv --python 3.11 .venv-uni
PY=.venv-uni/bin/python
uv pip install --python "$PY" -e ".[dev]"
uv pip install --python "$PY" -e third_party/uni-robot-agent
install_kinematics "$PY"
echo "ready: $PY"
