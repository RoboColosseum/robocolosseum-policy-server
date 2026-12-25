#!/usr/bin/env bash
# Create harnesses/.venv-amp: the environment the AMP1 harness (amp1_basic) runs in.
#
# AMP is installed from third_party/ml-amp, unmodified, with its own base
# dependencies only (Python 3.11 as its pyproject requires). Its robot server,
# gateway, agent loop and kernel run from this environment as separate
# processes; the model's code runs in AMP's bubblewrap kernel (apt install
# bubblewrap). MuJoCo reads I2RT's station model, from which the adapter
# declares the robot and its collision meshes to AMP.
set -euo pipefail
cd "$(dirname "$0")/.."
git -C .. submodule update --init --depth 1 harnesses/third_party/ml-amp
uv venv --python 3.11 .venv-amp
PY=.venv-amp/bin/python
uv pip install --python "$PY" -e ".[dev]"
uv pip install --python "$PY" -e third_party/ml-amp
# The counting model proxy (same HTTP pieces as uni-robot-agent's) and the station model reader.
uv pip install --python "$PY" "httpx>=0.27" "starlette>=0.37" "uvicorn>=0.30" "mujoco==4.1.0"
echo "ready: $PY"
