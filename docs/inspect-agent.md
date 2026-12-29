# Inspect Agent backend

`inspect_agent` runs Inspect Robots' LLM policy behind the existing binary
Protobuf Local Protocol. DROID remains on the Robot Client. No robot SDK,
local GPU, model weights, or model subprocess is needed on the Policy Server.
Images, state, and instructions go to the selected cloud API and incur
provider charges. Franka and YAM retain joint-position control. SO101 may use
seven-value EEF deltas internally while preserving its six-value public
joint-position contract; see the [SO101 guide](so101.md).

## Install and start

From the Policy Server checkout:

```bash
uv sync --locked --extra agent --extra droid
cp configs/local-runtime-agent.yaml.example configs/local-runtime.yaml
```

The optional extra pins Inspect core and Agent to the same Git commit,
`22a4da62776575723c0d6285315fc32cdc0cddf5`, which includes the SO101 EEF
agent semantics and Claude Code login. Both `uv` and `pip install -e '.[agent]'`
use the pinned source. Existing installations without this extra do not import
Inspect or install its HTTP dependencies.

Fill in `joint_low`, `joint_high`, `joint_max_step` (seven numbers each),
`gripper_open_value`, and meaningful `robot_notes` for the actual rig. The
example intentionally refuses preparation until bounds and polarity are set.
These limits validate each returned target; they are not collision checking
or evidence that a particular real-world trajectory is safe.

Start the server after configuring the rig:

```bash
.venv/bin/colosseum-policy-local
```

With no `backend.name`, the runtime automatically dispatches each assigned
model: LLMs use Inspect and VLAs use the VLA runtime with a registered model adapter. The default configuration path is
`configs/local-runtime.yaml`; `--config` can select another file. Install the
extras once as above; the direct executable keeps those installed dependencies.

Client sends its `robot_type` directly in preparation. Inference adapters check
robot compatibility; the Client alone owns hardware drivers. Existing built-in
model adapters and the LLM robot contract support Franka. Other robots require
implemented adapters; they never silently fall back to Franka.

Flat `backend.options` are shared; optional `llm` and `vla` mappings override
them for each type. Existing explicitly named backends and `--robot` overrides
remain supported. Leave `--robot` unset for automatic dispatch. To serve a
mixed evaluation, include both VLA and LLM entries in `models`, retaining each
VLA's adapter, endpoint and launcher. Automatic dispatch does not download or
configure unregistered models. Router assignments must match the catalog.

## Unified model descriptor

The public descriptor uses a single model name, not separate provider and
model-ID fields:

```yaml
model_type: llm
name: grok-4.7
url: https://api.x.ai/v1
revision: "4.7"
action_space: joint_position
action_dim: 8
control_hz: 15
max_horizon: 150
```

`name` is the exact API model name. `url` is the approved API base URL. An
internal adapter table selects Responses, Chat Completions, or Messages.
`revision` is a catalog version label (Grok uses `"4.7"`), not an API model selector.
It is still matched between Router and Policy Server and retained in evaluation
records; it does not pin the provider's weights.
Provider aliases may change; use snapshot names when providers expose them.

For `model_type: vla`, `url` retains its Hugging Face repository meaning and
`revision` must remain a 40-character commit. Omitting `model_type` preserves
legacy VLA behavior. Existing empty/default VLA descriptors retain the old
Protobuf dictionary. `model_type` and `name` are additive optional fields.
The local-only `endpoint: inprocess://inspect-agent` selects the agent runtime;
it is not sent by Router. VLA local endpoints continue to select model services.

## Client-owned API keys (BYOK)

No `llm_access_token` is used. Configure the Robot Client:

```yaml
policy_server_url: ws://127.0.0.1:8000  # or a trusted WSS endpoint
llm_api_keys:
  openai: env:OPENAI_API_KEY
  xai: env:XAI_API_KEY
  anthropic: env:ANTHROPIC_API_KEY
  google: env:GEMINI_API_KEY
  alibaba: env:DASHSCOPE_API_KEY   # Qwen (Alibaba's Qwen Cloud)
  moonshot: env:MOONSHOT_API_KEY   # Kimi (Moonshot AI)
  openrouter: env:OPENROUTER_API_KEY  # optional: Qwen and Kimi through OpenRouter
```

Direct key strings are also accepted. `env:VARIABLE` keeps keys outside YAML.
Unset/empty variables are omitted. Clients with no configured keys retain
VLA-only assignments. A Client with only an xAI key can receive Grok or VLA,
not GPT or Claude. All three keys allow all three providers, subject to the
registered policy's enabled state and normal pairing rules.

Router receives only `llm_api_urls` in the assignment request, never keys.
This is a capability declaration, not proof that a key is valid or an access
permission. An invalid key fails at the provider, billed to no other account.
Currently only local inference mode supports this flow; the outbound remote
Policy SDK route has no BYOK credential delivery.

Client sends only the assigned model's key in the direct Policy Server
`prepare.api_key` field. The key is not echoed in `ready`, stored in Router,
written in transcripts, or used for another session. Typed LLM sessions refuse
to fall back to the Policy Server host's own keys. The per-agent HTTP client
holds the key in memory until cleanup; Python does not guarantee secure memory
erasure. Only send keys to a trusted Policy Server.

To keep keys on one central device instead of every workstation, configure a
[key server](key-server.md). The Policy Server then fetches the key at the start
of each trial and ignores the one the Client sends.

Credential delivery requires `wss://` or literal loopback `ws://` (including
an SSH tunnel). The runtime listener itself stays on loopback; use the existing
SSH tunnel or a TLS proxy for a remote Robot Client.

| Name | API base | Wire |
|---|---|---|
| `gpt-6-astra` | `https://api.openai.com/v1` | Responses |
| `grok-4.7` | `https://api.x.ai/v1` | Chat Completions |
| `claude-opus-5-5` | `https://api.anthropic.com/v1` | Messages |
| `gemini-4-hydrogen` | Antigravity CLI (`agy`), or `https://generativelanguage.googleapis.com/v1beta/openai` | `agy -p`, or Chat Completions |
| `qwen4-35b-a3b` | `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1` (other regions: `https://<region>.maas.qwencloudapi.com/compatible-mode/v1`) | Chat Completions |
| `kimi-k3.1-pro` | `https://api.moonshot.ai/v1` (China: `https://api.moonshot.cn/v1`) | Chat Completions |

### Qwen4-35B-A3B and Kimi K3.1 Pro

`qwen*` models use the Client's `alibaba` key and `kimi-*` models its `moonshot`
key (Moonshot AI). Qwen runs on Alibaba's Qwen Cloud (qwencloud.com, an Alibaba
Cloud International account); `qwen4-35b-a3b` is the API name of the open-weights
`Qwen/Qwen4-35B-A3B`. The Router registers Qwen with Qwen Cloud's Singapore URL
and Kimi with its international URL (table above), `revision: rig-v1` and
`max_horizon: 150`; configure exactly those. Keys belong to one region: a key
from another region fails on these URLs, so set `api_base_url` in that model's
`backend_options` to the same region's URL (Qwen Cloud
`https://<region>.maas.qwencloudapi.com/compatible-mode/v1`, Kimi China
`https://api.moonshot.cn/v1`). The Router URL stays the model identity. Any
other `api_base_url` is refused. Alibaba Cloud Model Studio URLs
(`dashscope-intl.aliyuncs.com`, `dashscope.aliyuncs.com`) are still accepted.

Both models think on every call. Kimi K3.1 Pro always thinks and refuses a
request whose earlier tool-call turns lost their `reasoning_content`; Qwen4
reads earlier reasoning when it is passed back. For these two providers the
backend keeps each reply's `reasoning_content` on the assistant turn it stores
(`keep_reasoning`, default true for them; false turns it off) and reads the
reply's token usage. `effort: low` is sent as `reasoning_effort: low`, which both
accept. Kimi fixes `temperature`, so do not set one.

### Qwen and Kimi through OpenRouter (optional)

Set `llm_endpoint: openrouter` in a Qwen or Kimi model's `backend_options` to
call OpenRouter (`https://openrouter.ai/api/v1`) instead of Qwen Cloud or
Moonshot, with the Client's `openrouter` key. The Router descriptor stays the
same (configure the URLs above); the backend sends OpenRouter's model ID,
`qwen/qwen4-35b-a3b` or `moonshotai/kimi-k3.1-pro`. Each request names the model
maker as the only OpenRouter provider (`provider.only` `alibaba` or `moonshotai`,
no fallback, `require_parameters`), so the same weights serve every turn and
OpenRouter's resellers never see the camera images. The trial's agent record
(`agent-logs/<id>.json`) gives the `api_base_url` it called. OpenRouter returns the
reasoning as `reasoning_details`, which is kept on each assistant turn like
`reasoning_content`. A Client uses its `alibaba` or `moonshot` key when it has
one and its `openrouter` key otherwise, so give a Client only the OpenRouter key
for a Policy Server set to OpenRouter. The Policy Server refuses a mismatched key
before any call: an OpenRouter key (`sk-or-...`) on the direct path, or any other
key with `llm_endpoint: openrouter`. `llm_endpoint: openrouter` cannot be combined
with `api_base_url` or SO101 EEF.

DeepSeek (`deepseek-*` models) runs only through OpenRouter: it needs
`llm_endpoint: openrouter` and the OpenRouter key. The backend sends
`deepseek/<name>`, for example `deepseek/deepseek-v4.1-flash-1017`, with
`provider.only` `deepseek`, DeepSeek's own servers.

Gemini needs a Client with the `google` key provider (`GEMINI_API_KEY`). The
Router registers it as policyId `gemini-4-hydrogen-yam` and sends the model name
`gemini-4-hydrogen`, with `url: https://generativelanguage.googleapis.com/v1beta`,
`revision: '0'` and `max_horizon: 180` (150 for the other LLMs). Configure
exactly those (not the `-yam` policyId); any other value fails the run with
`unregistered model`. `url` and `revision` only identify the model. The Client
offers Gemini to the Router's `/api/eval/next` as provider `google` with that url.

### Gemini through the Antigravity CLI

The YAM example configs set `llm_endpoint: antigravity` on Gemini. The agent,
its prompts, robot tools and safety checks are unchanged; only the model call
goes through the official Antigravity CLI instead of HTTP. Install it once on
the Policy Server host (it lands in `~/.local/bin/agy`):

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy --version
```

No Google sign-in is needed. Each call runs `agy -p` in a fresh temporary
workspace with the Client's key as `GEMINI_API_KEY` and
`--settings '{"modelProvider": "gemini"}'`, so it bills that key's Google AI
Studio project and never reads or changes the host's own agy settings. The
camera frames are written into that workspace as PNGs and referenced with
`@path`, and `--json-schema` constrains the answer to one robot-tool call. The
model is `gemini-4-hydrogen-<effort>` (for example `gemini-4-hydrogen-medium`).
Headless agy denies its own tools that need approval, such as the shell.

Options under the model's `backend_options`: `agy_command` (path, default `agy`
on `PATH` or `~/.local/bin/agy`), `agy_timeout_s` (default 300) and
`agy_attempts` (default 2: a reply without the schema is retried once). A
command-line argument is limited to 128 KiB, so in a long trial the oldest turns
after the task message are left out of a call, with a note saying how many.
Each call adds agy's own system prompt (about 7k cached input tokens) and a few
seconds of CLI start-up. Set `llm_endpoint: official` to call Google's
OpenAI-compatible API directly instead.

`effort: low` is the default. Do not disable thinking for Opus 5.5. `ready`
means the configured API client initialized, not that cloud weights were
loaded or that live API access has been verified. Account access and available
credit are checked by the provider on inference.

## Observation and action contract

`prepare` begins an isolated conversation. `start_session(model, request)` and
`end_session()` are optional async backend hooks; existing stateless VLA
backends continue to implement only `infer()`. The runtime holds its existing
exclusive lock through startup, inference, and cleanup.

The first observation binds the agent's tools to the configured rig and
resets its scene. Subsequent observations retain the conversation. Inputs:

- RAW_RGB sensors `head_image` and `left_image` by default; names configurable.
- `joint_position`: seven finite radians inside configured bounds.
- `gripper_position`: one normalized value in [0, 1].
- Nonempty `instruction` and strictly increasing `control_step` within a session.

The agent sees an eight-element `joint_pos` field and tools named `move_joints`,
`done`, and `give_up`. Inspect uses 1=open internally. The backend explicitly
converts RobotEnv polarity on input and output, and binarizes the returned
gripper to match the existing DROID Client.

The agent generates interpolated joint targets. The backend validates shape,
finite values, bounds, frequency, and per-step joint changes before emitting
an ordinary `ACTION_PLAN`. It returns at most `max_horizon` rows. Longer
motions are truncated to a prefix and reconsidered using the next measured
observation; `control_step` is the executed robot step, not the inference count.
This backend does not use Inspect's rollout/approver loop, so its own bounds
and step validation are mandatory. Actual execution and pacing stay in the
Robot Client.

Cloud calls can exceed the Client's default 30-second `deadline_ms`; adjust
that deadline according to measured latency. Increasing it does not make
LLM inference run at the 15 Hz robot control rate. On timeout the runtime sends
`INFERENCE_TIMEOUT`, discards the late result, and drains the synchronous HTTP
worker before admitting another session. Cleanup can wait for the provider
HTTP timeout (up to minutes); it never lets a late worker mutate a new trial.

## Stop requests and records

`done` and `give_up` latch a fixed hold target at the measured joint positions.
The gripper keeps its last executed binary command; if no command has been
executed, its measured position is thresholded into a binary command. The
backend returns this same target as a one-step `ACTION_PLAN` on each subsequent
observation, without further LLM calls. Measured absolute joint/gripper bounds
still apply. Holding does not reject target-minus-measured drift or move the
latched target with each observation. Normal agent-generated actions retain
their per-step joint limits. The Client's own action validation still applies.

The Client continues until the operator presses Enter or the task reaches
`max_steps`, then follows its normal finish and manual scoring flow. An agent's
self-report never marks success. A new session clears the hold state.

Each session writes a randomly named JSON record under `log_dir` with run ID,
public model identity, stop reason, stop step, stop detail, hold target, and
Inspect metadata. Inspect also writes
its image-free transcript and reported token usage there. Records are local;
they are not uploaded into Router eval logs. Log files may still contain task
and scene information.

### Raw provider calls and reasoning

Raw provider capture is off by default. Set `wire_capture: true` in the LLM
options to keep each provider call's request body and full JSON response,
reasoning included, in `wire/<id>/trial-e0/calls.jsonl` under `log_dir`, with
camera images stored once as `wire/<id>/blobs/<sha256>.png`. The record's
`metadata.wire_capture` gives the path of the calls. Request headers, and so API
keys, are not captured.

GPT returns its reasoning encrypted. With `wire_capture: true` the backend
therefore also asks OpenAI for a readable reasoning summary, which the captured
response then contains; the captured request does not show the added field.
`reasoning_summary` selects `auto` (the default with a capture), `concise` or
`detailed`; `false` turns it off. It applies only to GPT on the Responses wire at
`api.openai.com`, not to relays or other providers. OpenAI refuses summaries for
an organization it has not verified: the call is then sent again without one, and
the rest of the session does not ask for them.

## Validation

```bash
uv sync --locked --extra dev --extra agent --extra droid --extra demo
uv run --no-sync pytest -q
```

Agent tests use actual Inspect provider clients with `httpx.MockTransport`;
no API key with real privileges, cloud billing, robot, or downloaded model is
involved. They cover all three wires, Protobuf framing, conversation isolation,
stop requests, timeout cleanup, sensor/state conversion, and motion limits.
Passing these tests does not establish live API access or physical performance.
