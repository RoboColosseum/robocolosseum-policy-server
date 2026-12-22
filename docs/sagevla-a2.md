# SageVLA-A2 in Colosseum

The `sagevla_a2` worker runs [SageVLA-A2](https://github.com/Sage-PhysicalAI/SageVLA-A-series)
(`Qwen/Qwen3.5-4B` VLM + 825M flow-matching action expert with 32-frame visual
history and optional `Memory / Scene / Subtask` text reasoning) behind
Colosseum's loopback HTTP `/act` service.

## Action & Observation Contracts

| Checkpoint | Robot | Adapter | `stats.json` Key | Action Space & Dim | Rate / Horizon | Gripper Range | Cameras Used |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `InternRobotics/SageVLA-A2-base` (`de8f3625c0e65c2b8a9601bf6b0e59df76b60f7a`) | `yam` | `sagevla_a2_yam` | `dual_arm_6dof` | `joint_position`, 14-D | 30 Hz, 15 steps | `[0, 1]` (`0`=closed, `1`=open) | `head_image`, `left_image`, `right_image` |
| `InternRobotics/SageVLA-A2-base` (`de8f3625c0e65c2b8a9601bf6b0e59df76b60f7a`) | `franka` | `sagevla_a2_franka_eef` | `franka_droid_eef` | `cartesian_position`, 7-D (`[x,y,z,roll,pitch,yaw,gripper]`, extrinsic `xyz` Euler) | 15 Hz, 15 steps | `[0, 1]` (`0`=open, `1`=closed) | `head_image`, `left_image`, optional `right_image` |
| `hxma/SageVLA-A2-RoboColosseum` (`fcbb5f21f048d07b17adfa74c7205dced01c7e2c`) | `yam` | `sagevla_a2_yam` | `bi_yam_follower` | `joint_position`, 14-D | 30 Hz, 15 steps | `[0, 1]` (`0`=closed, `1`=open) | `head_image`, `left_image`, `right_image` |
| `hxma/SageVLA-A2-RoboColosseum` (`fcbb5f21f048d07b17adfa74c7205dced01c7e2c`) | `franka` | `sagevla_a2_franka` | `robocolosseum_droid` | `joint_position`, 8-D | 15 Hz, 15 steps | `[0, 1]` (`0`=open, `1`=closed) | `head_image`, `left_image`, optional `right_image` |
| `hxma/SageVLA-A2-RoboColosseum` (`fcbb5f21f048d07b17adfa74c7205dced01c7e2c`) | `so101` | `sagevla_a2_so101` | `so_follower` | `joint_position`, 6-D (`joint_frame: current`, deg) | 30 Hz, 15 steps | `[0, 100]` (`0`=closed, `100`=open) | `head_image`, `left_image` |

- **Expected GPU memory:** ~10.5 GiB PyTorch allocated in `bfloat16` (~12–14 GB
  total VRAM including CUDA context; recommend station GPU ≥ 16 GB VRAM).
- **Inference latency & YAM arena suitability:** With `flash_attention_2` and
  `FlowSampler` CUDA graph capture, the fine-tuned checkpoint
  (`hxma/SageVLA-A2-RoboColosseum`, `--sagevla-reasoning-mode none`) runs at
  **~0.22–0.29 s per chunk** (A800 `bfloat16`), suitable for real-time arena
  evaluation across YAM, Franka, and SO-101. For zero-shot evaluation, the
  pretrained checkpoint (`InternRobotics/SageVLA-A2-base`) relies on
  autoregressive `Memory / Scene / Subtask` text reasoning
  (`--sagevla-reasoning-mode text`), which takes **~2.4–2.6 s per 0.5 s chunk** on
  3-camera YAM (~1.4 s per 1 s chunk on Franka EEF). Because of this latency,
  **only the fine-tuned checkpoint (`hxma/SageVLA-A2-RoboColosseum`) is suitable
  for real-time YAM arena evaluation** under default settings; if ~0.25 s/chunk
  latency is specifically required to run `SageVLA-A2-base`, pass
  `--sagevla-reasoning-mode none` to skip text generation (trading off zero-shot
  subtask reasoning).
- **Franka EEF convention (`sagevla_a2_franka_eef`):** Wire state and actions
  are 7-D `[x, y, z, roll, pitch, yaw, gripper]` in the Franka base frame using
  **extrinsic `xyz` Euler angles** (`Rotation.from_euler("xyz", [roll, pitch, yaw])`,
  `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`) and wire gripper **`0` = open, `1` =
  closed** (matching DROID 1.0.1). Inside `SageVLAA2Runtime`, the gripper is
  negated (`-gripper` in `[-1, 0]`, larger = more open) and poses are mapped
  through the canonical UMI tool-frame rotation before unnormalizing and
  converting back to base-frame extrinsic `xyz` and `[0, 1]` (`0` = open,
  `1` = closed) on return.
- **Original model output (`raw_actions`):** The model predicts 50-step chunks;
  the worker returns the full unclipped 50-step prediction in `raw_actions` with
  `raw_action_source: "model_output_before_action_safety_clipping"`, alongside
  the gripper-clipped prefix `actions[:return_steps]`.
- **Episode history:** All embodiments default to `return_steps = 15` (`max_horizon: 15`),
  aligning chunk observations directly with the 32-frame `context_slot_stride = 15`
  training video history grid (and zero-order holding observed head frames onto
  the 15-step history grid if `return_steps > 15`). Adapters forward
  `Observation.control_step`, and the worker resets its head-camera history buffer
  and language memory automatically whenever `control_step == 0` (or decreases at
  a new trial boundary).

## Dedicated GPU Environment

Pin `Sage-PhysicalAI/SageVLA-A-series` at commit
`3a6b7a46aa479dd0b6a3af6a59ada366b3e34dd8` and apply its required Qwen3.5
`transformers==5.2.0` replacement files:

```bash
git clone https://github.com/Sage-PhysicalAI/SageVLA-A-series.git third_party/SageVLA-A-series
cd third_party/SageVLA-A-series
git checkout 3a6b7a46aa479dd0b6a3af6a59ada366b3e34dd8

conda create -y -n sagevla python=3.11
conda activate sagevla
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -c ~/colosseum-policy-server/configs/data/sagevla-a2-constraints.txt transformers==5.2.0
pip install -c ~/colosseum-policy-server/configs/data/sagevla-a2-constraints.txt -e .
pip install flash-attn==2.8.3 flash-linear-attention==0.5.0 causal-conv1d==1.6.1 --no-build-isolation

TRANSFORMERS_DIR="${CONDA_PREFIX}/lib/python3.11/site-packages/transformers/"
cp -r src/lerobot/policies/sagevla_a2/transformers_replace/models "${TRANSFORMERS_DIR}"

pip install --no-deps -e ~/colosseum-policy-server
command -v colosseum-policy-model
```

## Download Weights (Offline Worker Assets)

Workers run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Download the
backbone (`Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) and
the target SageVLA-A2 checkpoint(s) ahead of time (`FAST` and `IBQ` tokenizers
are not loaded during `action_first` flow-matching deployment):

```bash
hf download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir models/Qwen3.5-4B

hf download InternRobotics/SageVLA-A2-base \
  --revision de8f3625c0e65c2b8a9601bf6b0e59df76b60f7a \
  --local-dir models/SageVLA-A2-base

hf download hxma/SageVLA-A2-RoboColosseum \
  --revision fcbb5f21f048d07b17adfa74c7205dced01c7e2c \
  --local-dir models/SageVLA-A2-RoboColosseum
```

## Worker Startup and Synthetic Check

```bash
conda activate sagevla
colosseum-policy-model sagevla_a2 \
  --robot-type yam \
  --checkpoint ~/colosseum-policy-server/models/SageVLA-A2-RoboColosseum \
  --source-root ~/colosseum-policy-server/third_party/SageVLA-A-series \
  --base-model ~/colosseum-policy-server/models/Qwen3.5-4B \
  --port 8210
```

In another terminal:

```bash
uv run --no-sync python scripts/check_yam_worker.py \
  --endpoint http://127.0.0.1:8210 --max-horizon 15 --timeout 120
```

For Local Policy launch configurations, copy
`configs/local-runtime-yam-sagevla-a2.yaml.example`,
`configs/local-runtime-franka-sagevla-a2.yaml.example`, or
`configs/local-runtime-so101-sagevla-a2.yaml.example` and replace `/path/to`
placeholders with local paths.
