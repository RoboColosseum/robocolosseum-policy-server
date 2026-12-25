# Robot agent harnesses on bimanual YAM and SO-101

The `harness` backend runs training-free robot agent harnesses from
harness-bench (on bimanual YAM and on SO-101, see [On SO-101](#on-so-101)) and
[ORAH](#orah-on-so-101) (on SO-101) behind the same Local Protocol as [`inspect_agent`](inspect-agent.md)
and [`inspect_capx`](inspect-capx.md). Each harness owns its control loop and
its model calls; the Policy Server feeds it the Client's observations and
returns its joint targets as normal `joint_position` action plans (14 values
on YAM, 6 on SO-101).
The Robot Client is unchanged and keeps the hardware.

| Model name suffix | Harness | Robots | What the model does |
|---|---|---|---|
| `-show-harness` | [Show-Harness](https://github.com/showlab/Show-Harness), zero-shot mode | YAM (dual-arm mode), SO-101 (single-arm mode) | Plans stages, then picks one motion word per arm per step (move 2-4 cm, grasp, release, done) from the images; on YAM a final visual check decides |
| `-uni-agent` | [uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent), `clean` tools | YAM, SO-101 | Claude Code (Claude) or Codex (GPT) in one session with four tools: `move` (absolute gripper poses), `hold`, `capture_scene`, `finish` |
| `-amp1-basic` | [AMP](https://github.com/apple-aiml-research/ml-amp) AMP1, `amp1_basic_noperc_rgb_only_nocal` | YAM, SO-101 | Writes Python against AMP's robot SDK in a persistent kernel, calls `finish_episode` |
| `-orah` | [ORAH](https://github.com/BY571/ORAH), Open Robot Agent Harness | SO-101 | Explores with tools (look, move joints or the tip, run Python in a persistent kernel, save skills and notes), then makes one inference attempt from a fresh kernel and calls `finish` |

For example `claude-fable-5-2-show-harness` or `gpt-6-astra-uni-agent`. The
provider comes from the name prefix; only `claude-*` and `gpt-*` are supported,
the two APIs the harnesses were built and checked against (Anthropic Messages,
OpenAI Responses; AMP reaches GPT through its own chat-completions client). The
API model is the name without the suffix, or `backend_options.api_model`.

## Which harnesses, and why only these

harness-bench evaluates nine harness configurations. Each needs a sensor tier;
a RoboColosseum YAM Client sends three RGB cameras and the joint state, plus
aligned depth and intrinsics of the head camera on request, and no camera
poses. That is harness-bench's "contract" tier, so the harnesses that run on it
are ported:

| harness-bench | Needs | Here |
|---|---|---|
| `show_harness`, `uni_agent`, `amp1_basic` | contract (RGB, joints) | ported |
| `baseline`, `capx_yam` | contract | not ported: the same Inspect Robots policies are already served natively (`inspect_agent`, `inspect_capx`) |
| `hexashell`, `amp1_full`, `agp` | depth and intrinsics on all three cameras, every camera's pose, the right arm base in the left base frame | not ported: the Client sends neither |
| `ora` | the above plus a fourth, overhead camera | not ported |

## Install

The harnesses' dependencies collide with each other and with this server's, so
each runs in its own environment as a worker process. The adapter code and
I2RT's YAM station model are in [`harnesses/`](../harnesses/README.md); the
harnesses themselves are git submodules there, at the commits harness-bench
pins. From the repository root:

```bash
git submodule update --init --depth 1 harnesses/third_party
sudo apt install bubblewrap            # uni-robot-agent, AMP1 and ORAH sandbox the model's session and code
harnesses/scripts/setup_show_env.sh    # harnesses/.venv-show
harnesses/scripts/setup_uni_env.sh     # harnesses/.venv-uni
harnesses/scripts/setup_amp_env.sh     # harnesses/.venv-amp
harnesses/scripts/setup_orah_env.sh    # harnesses/.venv-orah (SO-101)
```

The Policy Server itself needs no new extra; install it as usual (for example
`uv sync --extra agent`). Start it from the repository root, where the default
worker paths resolve.

## Configure

Start from [`configs/local-runtime-yam-harness.yaml.example`](../configs/local-runtime-yam-harness.yaml.example).
The shared `llm` mapping keeps the YAM rig options (`joint_low`, `joint_high`,
`joint_max_step`, `sensors`, `max_llm_calls`, `log_dir`); its `effort` belongs
to the tool-calling agent and does not apply. The `harness` mapping adds:

| Key | Default | Meaning |
|---|---|---|
| `effort` | `medium` | Reasoning effort of every model call (harness-bench's value) |
| `gripper_max_step` | `0.15` | Largest gripper change per step; match the Client |
| `python` | `harnesses/.venv-<show\|uni\|amp>/bin/python` | Interpreter of each harness's environment, keyed `show_harness`, `uni_agent`, `amp1_basic` |
| `harness_settings` | none | Per-harness options, below |
| `llm_endpoint` | `official` | Only `official`: the provider's own API with the Client's official key |
| `api_base_url` | none | A loopback LLM router instead of the provider (as harness-bench's local router); it is sent `provider/model` names |

`max_llm_calls` (default 30, as in harness-bench) counts every model request a
harness makes, including planning, final checks and Claude Code's own helper
requests; when it is spent the harness gives up with "LLM call budget exhausted".

`harness_settings`:

- `show_harness.calibration`: Show-Harness's rig measurements, any of
  `z_floor_m` (lowest tool height above the arm base plane, default 0.005),
  `empty_width_m`, `open_width_m`, `close_threshold_m` (gripper widths, m),
  `gripper_settle_s`, `begin_joints` (six radians, both arms' start pose) and
  `begin_seconds`. The defaults were measured on harness-bench's simulated
  station; measure `z_floor_m` on the rig.
- `uni_agent`: `min_tool_z_m` (lowest tool height, default 0.0, the arm base
  plane), `joint_jump_limit_rad`, `min_step_ticks`, `settle_ticks`,
  `joint_step_rad`, `gripper_step`, `hold_position_m`, `hold_orientation_rad`.
- `amp1_basic`: AMP's own episode limits `max_turns`, `wall_s`,
  `max_cost_usd`, `idle_timeout_s`, `episode_timeout_s`.

Model entries use the usual typed LLM descriptor with
`endpoint: inprocess://inspect-agent` and `robot_type: yam`. The Router assigns
them like any other LLM policy once it registers each name with the same public
fields: `name`, `model_type: llm`, `url`, `revision`, `action_space`,
`action_dim` and `max_horizon` (the Router sets `control_hz`). A Router model
whose fields differ fails with `unregistered model`.

In the Client config, raise `deadline_ms` (for example to `600000`). uni-robot-agent
and AMP1 start a coding agent and may think for minutes before a move, and
the 30000 ms default ends the run first.

## What a harness sees and sends

The worker gives each harness the view harness-bench's real YAM embodiment
gives it, so the adapters run unmodified:

- `state["joint_pos"]`: left joints 1-6 (radians), left gripper, right joints
  1-6, right gripper, with the **measured** grippers (0 closed, 1 open).
- images `top_cam`, `left_cam`, `right_cam`: the Client's `head_image`,
  `left_image`, `right_image`.
- the action space: the rig's joint bounds and per-step limits, 30 Hz.

No depth is requested from the Client. Each arm's poses are in that arm's
own base frame, computed from I2RT's YAM URDF with the LINEAR_4310 tool point.

Returned targets are clamped to the joint bounds and limited to
`joint_max_step` and `gripper_max_step` per step from the previous command
(the Client's `clip_commanded` rule; harness-bench's embodiment clamps to the
bounds and leaves pacing to the harness, and the harnesses pace well inside these
limits, so a limited row is rare and counted in the record). Chunks longer than `max_horizon` are sent in parts; the harness sees the
next observation only after the whole chunk. AMP1 sends one step per
observation, so it makes one inference round trip per 30 Hz step.

When a harness ends the trial, `done` (Show-Harness's final check passed,
uni-robot-agent's `finish(success)`, AMP1's `finish_episode`) or `give_up`
(anything else: its own limits, the call budget), the backend holds the
measured joints with the last commanded grippers, as the other LLM backends
do. The Client then follows its normal operator scoring; a harness's own
verdict never marks success. A model API failure fails the inference
(`INFERENCE_FAILED`), as harness-bench counts it an infrastructure error.

## Records

Each session writes `<log_dir>/<id>.json` with the model, `policy` (the
harness), stop reason, step and detail, the number of action chunks and of
rate-limited rows, and the harness's own transcript (model requests, usage,
its run summary). The worker's output is in
`<log_dir>/harness-<harness>-<time>-<id>.log`, and each harness's own logs
(Show-Harness's episode log, uni-robot-agent's session, AMP's episode trace)
under `<log_dir>/harness/<harness>/`. Records stay local.

## Safety and rig assumptions

These checks bound each target; they are not collision checks. Keep the
emergency stop within reach and supervise every trial.

- On YAM, Show-Harness's motion words are defined through the images: on harness-bench's
  station both the overhead and the wrist cameras show the arm's +x toward the
  image top and +y toward the image left, so `MV_FWD` moves the gripper toward
  the base. Check that the rig's cameras are mounted the same way. SO-101's
  rig assumptions are in [On SO-101](#on-so-101).
- On YAM, AMP1 declares the robot to its planner from I2RT's station model: bases
  0.61 m apart, parallel, facing +x, the table at the base plane. Its
  collision checks between the arms and with the table assume that layout.
- uni-robot-agent refuses tool targets below `min_tool_z_m` and IK solutions
  that jump more than `joint_jump_limit_rad`; nothing else checks collisions.
- The model's code and sessions run under bubblewrap with no network and no
  access to this repository or the host's keys; the worker receives only the
  Client's key for the assigned provider, and no other `*API_KEY*` variable
  from the server's environment.

## Validation

```bash
uv run --no-sync pytest -q tests/test_harness_backend.py tests/test_harness_end_to_end.py
```

`test_harness_backend.py` drives the backend against a scripted worker over
the real socket and subprocess. `test_harness_end_to_end.py` runs each harness
in its environment against a scripted Messages API and skips a harness whose
environment is not built. Neither uses an API key, a robot or the network.

## On SO-101

Show-Harness, uni-robot-agent and AMP1 basic also run on a single SO-101 arm,
with the same names (for example `claude-fable-5-2-show-harness`) and the
config [`configs/local-runtime-so101-harness.yaml.example`](../configs/local-runtime-so101-harness.yaml.example).
The adapter picks the robot from the session's contract. The model sees one
arm and the Client's two cameras: `head_image` as the overview camera and
`left_image` as the wrist camera.

The SO-101 Client sends LeRobot calibrated degrees and a gripper of 0 closed to
100 open. The adapters convert to radians and a 0..1 gripper at their edge,
and convert back for the action plan. Tool poses come from TheRobotStudio's
`so101_new_calib.urdf` (Apache-2.0, `harnesses/colosseum_harnesses/assets/so101`).
Its joint zeros are LeRobot's calibrated zeros, so the Client's angles are the
model's angles; an arm calibrated elsewhere gives wrong tool poses. The base
frame is the URDF's `base_link`: x forward, y left, z up, origin on the base's
centre line at about table height.

The SO-101 has five arm joints. It reaches a position and can roll the wrist,
but it cannot point the gripper out of the vertical plane through its turning
axis. Each harness tells its model this, and handles an orientation the arm
cannot reach:

- **Show-Harness** runs its single-arm mode. Its motion words keep the start
  orientation as well as the arm allows. Its single-arm mode has no final
  visual check: the run ends `done` when the model marks the last stage done,
  and an operator message is added to the task instead of starting a replan.
  The motion words are defined through the images, so the camera layout is an
  assumption: by default the overview camera faces the robot from across the
  table (image bottom = away from the base = `MV_FWD`, image left = the robot's
  right = `MV_LEFT`), and the wrist image is turned 180° so the fingertips are
  at the top, as upstream's SO-101 setup does. Set
  `harness_settings.show_harness.calibration` to the rig's layout: `mv_fwd`,
  `mv_left`, `overview_rotation_degrees`, `wrist_rotation_degrees`, and the
  measured `z_floor_m`, `jaw_open_m`, `empty_width_m`, `open_width_m`,
  `close_threshold_m`, `gripper_color` and `begin_joints` (degrees).
- **uni-robot-agent** gets one arm named `arm`. A pose is solved for its
  position, and the orientation as closely as possible. When the orientation
  misses by more than 3°, the arm's state carries an `orientation_note` saying
  so. Targets below `min_tool_z_m` are refused; it defaults to 0, the base
  origin, so set it to the measured table height.
- **AMP1 basic** declares the SO-101 to AMP's planner from the URDF: one
  five-joint arm, a parallel gripper on the URDF `gripper` joint (0 rad closed
  to 1.745 rad open, 7 cm nominal opening), the table at z = 0, and coarse
  collision boxes along the links (the URDF has no meshes). The model gets an
  extra reference page on what the SO-101 can reach. AMP reports an
  unreachable pose to the model's code as an error. `amp1_full` is refused on
  SO-101, since it needs depth and camera calibration.

Measure on the rig: the table height in the base frame, that the calibrated
zeros match the URDF's, the gripper opening at 0 and 100, and for Show-Harness
the camera directions.

## ORAH on SO-101

[ORAH](https://github.com/BY571/ORAH) (Apache-2.0) is not part of harness-bench.
It is the one harness from a wider search that runs on what a RoboColosseum
SO-101 Client sends: an overview and a wrist RGB camera and the joint state,
in LeRobot's calibrated degrees with the gripper 0..100, which is ORAH's own
unit. It needs no depth and no camera calibration; the model learns how the
cameras relate to the arm by moving it. Also checked, and not ported: Hebbian
RUA (fits SO-101 and bimanual SO-101 but is a Rust server with a 50 Hz
controller; a later candidate), OpenRUA (a ROS 2 graph in Docker, and its
grounding tools need depth, intrinsics and camera poses), RoboHarness and its
YAM adaptation (need every camera's pose and wrist depth; the adaptation has
no license).

Name a model `<llm>-orah`, for example `claude-fable-5-2-orah`, and start from
[`configs/local-runtime-so101-harness.yaml.example`](../configs/local-runtime-so101-harness.yaml.example).
Install with `harnesses/scripts/setup_orah_env.sh` (Python 3.12; LeRobot is
installed for its kinematics only, without torch) and bubblewrap.

How a trial runs:

- ORAH runs unmodified ([`third_party/orah`](../harnesses/third_party/orah),
  commit `281f209`): its run engine, tools, prompts, daemon, motion controller
  and safety envelope (joint limits, the table, a workspace, joint and tip
  speed caps). The adapter replaces only ORAH's arm and camera backends with
  the Client. A move's waypoints, planned at 30 Hz, leave as one chunk; ORAH
  then lets the arm settle by holding the last waypoint a few steps at a time,
  as it does on hardware, and corrects gravity sag as it does there.
- ORAH explores, saves skills and notes, and requests an inference attempt.
  There is no operator in a RoboColosseum trial, so the request is accepted at
  once, **without a scene reset** (ORAH's prompt says the operator resets the
  scene; here the attempt starts where exploring left it). The attempt runs in
  a fresh context and kernel, as in ORAH, and its `finish` ends the trial
  (`done`). `finish` while exploring, the call budget, a step limit, the `stop`
  tool or a stopped arm end it as `give_up`. ORAH's judge is not asked; the
  operator scores the trial.
- `max_llm_calls` is the whole trial's budget and ORAH's explore turn limit
  (the model sees the turns left). ORAH's own defaults are 80 explore turns
  and 40 per attempt, so raise `max_llm_calls` for harder tasks.
- Each trial starts with an empty library: nothing one trial learned reaches
  another (or the other side of an A/B pair).
- ORAH's server-side fallback for Claude (another model answers a declined
  turn) is turned off, so every turn is the assigned model's; the heartbeat
  watchdog is off, since the Client owns the arm and its stop.
- The model's code runs in ORAH's Jupyter kernel under bubblewrap: no network,
  no environment variables but ORAH's own (no API key), the system libraries,
  ORAH and its environment read-only, and only the trial's folder writable.
  The kernel reaches ORAH's daemon and Jupyter over unix sockets.

`harness_settings.orah` takes ORAH's rig settings: `table_z` (table height in
the arm's base frame, default 0), `table_margin`, `workspace` (default a
sector 0.12-0.35 m from the base axis, ±60°), `max_joint_speed_dps` (60),
`max_ee_speed_mps` (0.1), `joint_offsets` (degrees where this arm's zero sits
off the URDF's; ORAH's README describes measuring them), `home` (degrees;
default the pose the trial starts in) and `max_tokens`. ORAH's safety envelope
is only as good as these: measure `table_z` and the offsets on the rig.

On Claude, ORAH's requests ask the API to drop stale thinking blocks
(`prefix_mismatch_behavior: drop_block`, as AMP does). ORAH drops old images
once 12 are in context, which edits earlier turns; Claude Fable 5.2 rejects such
an edit with an error unless the request allows the drop. The model then thinks
again where blocks were dropped, which costs some output tokens.

Each trial's ORAH run folder (transcript, frames, events, code cells) and its
library are copied to `<log_dir>/harness/orah/<id>/`. Through a local router
(`api_base_url`) ORAH sends the bare model name, unlike the harness-bench
harnesses.

