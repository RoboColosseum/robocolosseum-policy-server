# Bimanual SO-ARM101 (`bi_so101`)

A bimanual SO-ARM101 station runs nine models on the Open track:

| Model | Kind | Runs on |
|---|---|---|
| `claude-fable-5-2` (Claude Fable 5.2) | LLM agent (Inspect Robots) | Anthropic |
| `gpt-6-2-astra` (GPT-6.2 Astra) | LLM agent (Inspect Robots) | OpenAI |
| `gpt-6-3-astra` (GPT-6.3 Astra) | LLM agent (Inspect Robots) | OpenAI |
| `gemini-4-neon` (Gemini 4 Neon) | LLM agent (Inspect Robots) | Google, through the Antigravity CLI (`agy`) |
| `gemini-helium` (Gemini Helium) | LLM agent (Inspect Robots) | Google |
| `qwen4-35b-a3b` (Qwen4-35B-A3B) | LLM agent (Inspect Robots) | OpenRouter, pinned to Alibaba's own servers |
| `kimi-k3.1-pro` (Kimi K3.1 Pro) | LLM agent (Inspect Robots) | OpenRouter, pinned to Moonshot AI's own servers |
| `deepseek-v4.1-flash-1017` (DeepSeek V4.1 Flash) | LLM agent (Inspect Robots) | OpenRouter, pinned to DeepSeek's own servers |
| `dream-1` (Dream-1) | VLA | Dream Labs' API, with Dream's IK on this computer |

None of them needs a GPU or downloaded weights. The Router picks the model for
each trial; the Policy Server serves whichever it is sent.

## The contract

Two SO-ARM101 arms, left first. Every value uses the Client's LeRobot calibration.

| | Values |
|---|---|
| `joint_position` (state) | 10: left `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, then the right arm's, in calibrated degrees |
| `gripper_position` (state) | 2: left, right, 0 closed to 100 open |
| Action | `joint_position`, 12 values at 30 Hz: left 5 joints, left gripper, right 5 joints, right gripper (same units) |
| Cameras | `head_image` (overhead), `left_image` (left wrist), `right_image` (right wrist) |

The Client must send `robot_type: bi_so101`.

## Install

Python 3.11 or newer (Dream's IK needs it; the LLM agents alone run on 3.10),
Git and [`uv`](https://docs.astral.sh/uv/). On the computer that hosts the Policy
Server:

```bash
git clone https://github.com/RoboColosseum/robocolosseum-policy-server.git
cd robocolosseum-policy-server
uv sync --locked --python 3.11 --extra agent --extra dreamlabs
# Dream-1 on SO-101 arms also needs Dream's IK, shipped in the dreamlabs library.
# 1.0.37 is the release that matches the pinned dreamlabs-client 1.1.3; newer ones need a newer client.
uv pip install 'dreamlabs==1.0.37'
```

`uv pip install` adds packages the lock file does not list, so later syncs need
`--inexact` to keep them (`uv sync --locked --inexact --extra agent --extra dreamlabs`).
It also moves NumPy to 2.2.6, which the rest of the Policy Server accepts.

Without Dream-1, `uv sync --locked --extra agent` is enough.

For Gemini, install the Antigravity CLI once (it lands in `~/.local/bin/agy`):

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy --version
```

## Credentials

- **Key server.** The example fetches the LLM and Dream-1 keys from the
  [central key server](key-server.md). Set `key_server.device_id` to this
  station's ID, or remove the block to use the keys below.
- **LLM keys** otherwise come from the Client with each trial: an Anthropic key
  for Claude, an OpenAI key for GPT, a Gemini API key (`llm_api_keys.google`)
  for Gemini, and an OpenRouter key (`llm_api_keys.openrouter`) for Qwen, Kimi
  and DeepSeek. A missing key only means the Router
  never assigns that model. See [Inspect agent](inspect-agent.md).
- **Dream-1's key**, without the key server, is read by the dream client on this computer, from the
  `DREAM_API_KEY` environment variable or from `~/.dreamlabs/credentials`:

  ```bash
  export DREAM_API_KEY=<your key>
  ```

Never put a key in a config file or in Git.

## Configure

```bash
cp configs/local-runtime-bi-so101.yaml.example configs/local-runtime-bi-so101.yaml
```

Then fill in, under `backend.options.llm`:

- `joint_low`, `joint_high`: the rig's safe operating limits, 10 values each,
  left arm first, in calibrated degrees. The agent refuses observed states and
  actions outside them.
- `joint_max_step`: the largest change per 30 Hz step, 10 values. 1 degree
  (30 degrees a second) is a careful start. Grippers move at most 5 a step.
- `robot_notes`: how the arms are mounted, which way each joint turns, the home
  pose, what each camera sees and where the workspace is. The agents read this.

Leave the model entries as they are: every field but `control_hz` must
match the Router's registration, or the trial fails with `unregistered model`.

## Start

```bash
uv run --no-sync colosseum-policy-local --config configs/local-runtime-bi-so101.yaml
```

The server listens on `ws://127.0.0.1:8000`; point the Client there. The
terminal shows `model_ready` when a trial starts. If a model fails to start,
the Client reports `MODEL_START_FAILED` and this terminal shows the reason.

For Dream-1, set the Client's inference deadline to `deadline_ms: 60000`:
each trial's first call waits for Dream's task planner.

## How Dream-1 runs on SO-101 arms

Dream-1 was trained on YAM arms. On another arm it answers the pose of each
hand, not joint angles, and the dream client turns those poses into this arm's
joints with Dream's own IK and its model of the SO-101 station arm
(`so101_faas`). The Policy Server asks for that with this session config:

```python
{"checkpoint": "dreamlabs/dream-1-beta", "strict": False, "action_hz": 20,
 "robot": "other_embodiment",
 "ik": {"arm": "so101_faas", "head": "eef"},
 "embodiment": {
     "state": {"left_arm": [0, 5], "left_gripper": [5, 6], "right_arm": [6, 11], "right_gripper": [11, 12]},
     "action": {"left_arm": [0, 5], "left_gripper": [5, 6], "right_arm": [6, 11], "right_gripper": [11, 12]},
     "video": {"overhead": "observation.images.overhead",
               "wrist_l": "observation.images.wrist_l", "wrist_r": "observation.images.wrist_r"},
     "head_camera": "overhead"},
 "timeout_ms": 30000, "_record": False}
```

Each observation goes out as `state.left_arm` / `state.right_arm` (5 joints in
the arm model's radians), `state.left_grip` / `state.right_grip` (0 closed to
1 open) and the frames `video.overhead`, `video.wrist_l`, `video.wrist_r`
(center-cropped to 16:9, 640 x 360 JPEG). The dream client adds each hand's
pose. Each reply's `q_l_chunk` / `q_r_chunk` (5 radians and a grip per row) is
converted back to the Client's degrees and 0-100 grippers, and played at 20 Hz
like on YAM.

Degrees become radians as `radians = sign * (degrees - zero)` per joint. By
default every sign is 1 and every zero is 0, which takes LeRobot's calibrated
zero as the arm model's zero. **That default is not verified on a real rig.**
If a joint turns the wrong way or sits offset, set `joint_sign` (each 1 or -1)
and `joint_zero_deg` (degrees) under `backend.options.dreamlabs`, 10 values
each, left arm first.

Before the first real trial, use Dream's own loop check: it drives the arms
through a small scripted motion with no model involved, checks that each joint
moves its own way and distance, and draws the arm model next to the pose the
loop reports. Clear the workspace, keep a hand on the e-stop, then:

```bash
uv run --no-sync python -m dream.check          # prints the address to use
DREAM_GATEWAY_URL=<that address> uv run --no-sync colosseum-policy-local --config configs/local-runtime-bi-so101.yaml
```

then run comparisons from the Client with `test: false` until this terminal
shows `model_ready` for `dream-1`. On that trial the real arms follow the check's
scripted motion instead of the model (`test: true` would drive the synthetic
robot and check nothing). Abort that comparison afterwards
(`colosseum-robot <config> --abort <evaluation id>`, reason "Dream joint check")
so it is not scored, and restart the Policy Server without `DREAM_GATEWAY_URL`.
Fix any joint the check flags with `joint_sign` / `joint_zero_deg` before
scoring Dream-1 trials.

### Playback limits

Each arm's targets are limited on their way to the Client, each arm on its
own: if one arm is blocked or far behind, the other carries on as normal.
These are the same limits as on a single arm (see "Dream-1 on a single
SO-ARM101" in [so101.md](so101.md)):

- `max_step_deg` (default 4): no joint target moves more than this per 30 Hz
  step, the arm's five joints slowed together so its hand keeps its direction.
  A plan that starts more than this from the arm's last command is eased in
  over at least 16 rows. `0` turns off both.
- `max_lead_deg` (default 20): no joint target gets more than this ahead of
  the measured joint. `0` turns it off.
- `raw_log_dir`: one JSON line per model reply, with both hands' answers.
  `measured_when_asked` holds 12 values: each gripper's opening is in column 5
  (left) and 11 (right).

**The limits are on by default**, so a pair now moves differently from before
even with an unchanged config. They were tested in simulation only, with
Dream's real joint solver: at `max_step_deg: 2.5` and `max_lead_deg: 20` the
largest target step fell from 4.6° to 2.5°, the fastest joint from 113°/s to
75°/s (from 210°/s to 121°/s after one arm was blocked for 1.2 s), and both
hands still came within 0.1 cm of their goals. The example config sets those
values. Grippers are not limited and already follow the model.

Before the first run, check the calibration of **both** arms (the travel and
zero-pose checks in [so101.md](so101.md)), start with `max_step_deg: 1.5` and
the arms well apart, and try a task for one hand before one that needs both.
When one arm is slowed and the other isn't, they can drift slightly out of
step; watch for this when both hands hold the same object.

Known limits:

- **Collisions.** Nothing in the Policy Server stops the arms hitting each
  other.
- **Five joints.** Dream's IK solves a full hand pose; a 5-joint arm cannot
  reach every orientation, so the IK settles on the nearest pose it can reach.
- **The gripper.** Dream officially supports parallel grippers. The SO-101 jaw
  pivots; Dream's arm model maps the grip to the jaw from 0 to 100, but how well
  the model grasps with it is untested.
- `pip install dreamlabs` without a version installs a release that needs a
  newer `dreamlabs-client` than the one this Policy Server pins.

The checks without a robot: `tests/test_dreamlabs_bi_so101.py` (with Dream's IK
installed, it also runs the wire through the dream client's real IK) and
`tests/test_inspect_bi_so101_joint.py`.
