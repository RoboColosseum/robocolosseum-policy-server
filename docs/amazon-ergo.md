# Amazon Ergo through Kiro

Amazon Ergo is a text-only model with 1.1 trillion parameters, too large to host
on our GPUs. The Policy Server reaches it through the official Kiro CLI
(`kiro-cli`), signed in on the Policy Server host. Either LLM backend can run
it:

| Name | Backend | What Ergo does |
|---|---|---|
| `amazon-ergo-capx` | [`inspect_capx`](inspect-capx.md) | Writes Python that calls SAM3, IK and the motion helpers |
| `amazon-ergo` | [`inspect_agent`](inspect-agent.md) | Proposes one robot-tool call per step, like the other LLM agents |

Ergo cannot see camera frames. Each frame reaches it as the note
`[camera image omitted: this model reads text only]`. Under CaP-X, the
generated code still sees the scene through SAM3 (`segment()`), so
`amazon-ergo-capx` can find objects. `amazon-ergo` gets only the joint state
and the task text.

## Install and sign in

On the Policy Server host:

```bash
curl -fsSL https://cli.kiro.dev/install | bash   # installs ~/.local/bin/kiro-cli
kiro-cli login
kiro-cli chat --list-models --format json          # must list amazon-ergo
```

Ergo needs a Kiro Pro plan or higher while it is in preview. Every call is
billed to the host's Kiro account. In testing, one short CaP-X prompt took
18-23 s and 0.2-0.5 credits, and a CaP-X episode makes up to `max_llm_calls`
(30) calls.

The host's login pays because Kiro gives a stored `kiro-cli login` precedence
over `KIRO_API_KEY`, and `KIRO_HOME` does not hide that login, so a key sent by
the Client could not be honoured. A host without a stored login can set
`KIRO_API_KEY` in the Policy Server's environment instead.

## Configure the Policy Server

Add the entries under `models`. The SO-101 values are shown here; for YAM use
`action_dim: 14`, `control_hz: 30` and `robot_type: yam`.

```yaml
- name: amazon-ergo-capx
  model_type: llm
  url: https://kiro.dev        # identifies the model only; never contacted
  revision: rig-v1
  action_space: joint_position
  action_dim: 6
  control_hz: 10
  max_horizon: 150
  endpoint: inprocess://inspect-agent
  backend_options:
    robot_type: so101
    llm_endpoint: kiro
- name: amazon-ergo
  model_type: llm
  url: https://kiro.dev
  revision: rig-v1
  action_space: joint_position
  action_dim: 6
  control_hz: 10
  max_horizon: 150
  endpoint: inprocess://inspect-agent
  backend_options:
    robot_type: so101
    llm_endpoint: kiro
```

`amazon-ergo-capx` also needs the `capx` mapping and a reachable SAM3 server,
as described in [Inspect CaP-X backend](inspect-capx.md). Both entries use the
shared `llm` options. The model's `backend_options` accept:

| Key | Default | Meaning |
|---|---|---|
| `llm_endpoint` | none | Must be `kiro`, as `antigravity` is for Gemini through `agy` |
| `kiro_command` | `kiro-cli` on `PATH`, else `~/.local/bin/kiro-cli` | The Kiro CLI |
| `kiro_timeout_s` | `300` | Longest wait for one call |
| `kiro_attempts` | `2` | Calls per model turn; a failed run or a malformed tool reply is retried |
| `api_model` | the name without `-capx` | Kiro model ID |

## Configure the Client

```yaml
llm_account_logins:
  kiro: kiro-cli
llm_deadline_ms:
  kiro: 600000
```

One CaP-X turn can take several Kiro and SAM3 calls before the arm moves, so
`llm_deadline_ms` gives Ergo 10 minutes per turn. Other models keep the Client's
`deadline_ms`. Keep `kiro_timeout_s` times `kiro_attempts` below it.

The Client sends no key for Ergo. Its preparation asks the Policy Server to use
the host's Kiro login (`auth_method: kiro-cli`). The two can be combined with
`anthropic: claude-code`.

The Router never assigns Ergo. It accepts only the `openai`, `xai`, `anthropic`
and `google` providers, so the Client does not offer `kiro`. Compare Ergo in
offline evals instead. With this login set, the offline stand-in in the Client
(`scripts/offline_router.py`) draws the `amazon-ergo` entries along with the
local VLAs. Kiro still needs the internet.

## How a call runs

`kiro_client.py` replaces the backend's HTTP client. The agent or CaP-X
prompts, tools, sandbox and safety checks are unchanged:

- One `kiro-cli acp` process (Agent Client Protocol, JSON-RPC over stdio)
  serves every call of a session, so Kiro starts and signs in once instead of
  once per call (2-5 s each). Each call still opens a fresh Kiro session in that
  process (about 50 ms) and sends the conversation as one prompt, so calls share
  nothing but the process.
- The process runs in a temporary workspace that holds only the agent
  `robocolosseum-robot`, which has no tools and may read nothing but that empty
  workspace. The client refuses every permission request, so Kiro can only
  answer.
- A call that times out is cancelled and its process stopped; the next call
  starts a new one, as it does after a crash. Ending the session stops the
  process, which also ends a call in flight.
- With robot tools, the answer must be one JSON tool proposal. kiro-cli has no
  output-schema option, so the reply is parsed, and a malformed one is retried.
- If Kiro reports a model other than the requested one, the call fails instead
  of crediting that answer to Ergo. kiro-cli otherwise continues with another
  model when it cannot set the requested one.
- `effort` is set when the Kiro session offers it. Kiro 3.8 offers no effort
  levels for `amazon-ergo` (`kiro-cli chat --effort low` warns "model
  'amazon-ergo' offers no effort levels"), so Ergo runs at its default effort.
  This is logged once per session. Only Amazon Bedrock
  (`global.amazon.ergo-1.0`) can lower it.

Most of a CaP-X turn is Ergo itself. In a live SO-101 run (2026-12-03), Kiro
calls took 11-50 s each, about 77% of the episode's wall time: 3.5-12 s to the
first token, then long hidden reasoning at the default effort. SAM3, the code
and the arm's steps between calls took 3-14 s. Even "What is 2+3?" takes Ergo
about 11 s.

Kiro adds its own system prompt and about 6k tokens of tool descriptions to
every call. Results therefore measure Ergo inside Kiro's harness, not Ergo
through a raw API like the other LLMs.
