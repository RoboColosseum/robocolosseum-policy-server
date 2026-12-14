#!/usr/bin/env bash
# Create harnesses/.venv-show: the environment the Show-Harness harness runs in.
# Each harness gets its own environment so their dependencies never collide.
#
# Show-Harness is not a package: its modules (core/, plugins/, interpreters/)
# are imported from third_party/show-harness, unmodified. Its requirements pin
# numpy<2 and opencv<4.12 for its own robots' toolchains, none of which is used
# here, so its pure-Python dependencies are installed without those pins (as in
# harness-bench).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh
git -C .. submodule update --init --depth 1 harnesses/third_party/show-harness
uv venv --python 3.11 .venv-show
PY=.venv-show/bin/python
uv pip install --python "$PY" -e ".[dev]"
# Show-Harness's base requirements (requirements/requirements.txt) minus the pins.
uv pip install --python "$PY" "opencv-python-headless>=4.10" "imageio>=2.35.1" \
    "imageio-ffmpeg>=0.5.1" "Pillow>=10.4.0" "PyYAML>=6.0.2" "requests>=2.32.3" \
    "scipy>=1.10" "zerorpc>=0.6.3"
install_kinematics "$PY"
echo "ready: $PY"
