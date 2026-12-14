#!/usr/bin/env bash
# Create harnesses/.venv-orah: the environment the ORAH harness (orah) runs in.
#
# ORAH is installed from third_party/orah, unmodified (Python 3.12 as its
# pyproject requires), with its own dependencies at the versions its uv.lock
# resolves, except LeRobot: ORAH uses LeRobot only for the SO-101 driver (not
# used here: the Robot Client drives the arm) and its placo kinematics, so
# LeRobot is installed without its dependencies (no torch) plus what that
# module imports. The model's code runs in ORAH's Jupyter kernel, which the
# adapter starts under bubblewrap (apt install bubblewrap).
set -euo pipefail
cd "$(dirname "$0")/.."
git -C .. submodule update --init --depth 1 harnesses/third_party/orah
uv venv --python 3.12 .venv-orah
PY=.venv-orah/bin/python
uv pip install --python "$PY" -e ".[dev]"
uv pip install --python "$PY" --no-deps -e third_party/orah
# ORAH's own dependencies (pyproject.toml), at its uv.lock versions where they matter.
uv pip install --python "$PY" "anthropic==2.14.0" "openai==3.60.0" "mcp==2.3.0" \
    fastapi uvicorn "httpx>=0.27" "pydantic>=2" "pyserial>=3.5" pyyaml platformdirs typer \
    opencv-python jupyter_client ipykernel
# LeRobot's kinematics module and what it imports; not the robot stack.
uv pip install --python "$PY" --no-deps "lerobot==0.7.0"
uv pip install --python "$PY" "placo==0.9.15" "cmeel-urdfdom>=4,<5" "cmeel-tinyxml2<11" huggingface_hub draccus
echo "ready: $PY"
