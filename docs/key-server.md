# Central key server

By default the Client sends the LLM provider key with each trial
([Client-owned API keys](inspect-agent.md#client-owned-api-keys-byok)). With a key server, the
Policy Server fetches the key from one central device at the start of each LLM or Dream-1 trial instead, so
workstations need not store provider keys. When the trial ends it reports the trial's token totals. If
the provider refuses a model call, it tells the key server at once.

## Set up a workstation

1. In the key server's web interface, add this workstation. It gives you a device ID and an AES key.
2. Save the AES key as one line, readable only by the user that runs the Policy Server. This reads
   it without showing it or putting it in the shell history:

   ```bash
   mkdir -p ~/.config/colosseum && (umask 077 && IFS= read -rs KEY && printf '%s\n' "$KEY" > ~/.config/colosseum/key.secret) && chmod 600 ~/.config/colosseum/key.secret
   ```

3. Add this top-level section to the runtime config and restart the Policy Server:

   ```yaml
   key_server:
     url: http://<key-device>:9180
     device_id: yam-station-1
     secret_file: ~/.config/colosseum/key.secret
     timeout_s: 10      # optional, at most 60
   ```

The section is checked at startup. The server refuses unknown settings, a secret file that group or
others can access, and a secret that is not exactly 32 bytes of URL-safe base64. Restart it after
changing the secret.

The Client is unchanged. It still needs an entry in `llm_api_keys` for each provider, because that is
how the Router learns which LLMs it may assign. The value can be the placeholder
`from-key-server`. A real key is only used as described under [Local keys](#local-keys).

## Which trials use it

Every `model_type: llm` trial that uses an API key, in both the agent and CaP-X, and every Dream-1 trial
(`backend: dreamlabs`). These do not use it and behave as before: other VLA models, Claude Code account logins, verification-only backends, and any
config without a `key_server` section.

The Policy Server asks for the model's registered `name` and the provider that its backend will call:

| Model name | Provider requested |
|---|---|
| `gpt-*` | `openai` |
| `grok-*` | `xai` |
| `claude-*` | `anthropic` |
| `gemini-*` | `google` |
| `qwen*` | `alibaba` |
| `kimi-*` | `moonshot` |
| any model with `llm_endpoint: openrouter` | `openrouter` |
| any model with `backend: dreamlabs` | `dream` |

The key server holds one key per provider. It must be valid for the endpoint the model is configured
to call: a relay key for a relay URL, or a key for the matching region.

## Only offering models that can run

`python -m colosseum_policy_server.key_status --config <runtime config>` says which of the config's LLMs and Dream-1 models have an
enabled key on the key server, without fetching any. The Client's eval GUI runs it before each evaluation and leaves out
providers whose key is paused, or missing both there and on the workstation, so the Router does not assign their models. To take a provider out of
evaluations on every workstation, pause its key on the key server. The key server must support `/v1/providers`.

## Review feedback

`python -m colosseum_policy_server.review_feedback --config <runtime config> --run-id <eval>` reads a prompt on standard
input and prints Claude's answer as JSON. The Client's eval GUI uses it for "Write from my observations", so a workstation
needs no Anthropic key for that. The command always calls `claude-haiku-5-5` at `api.anthropic.com`, so the key server's
Anthropic key must be an official one. Its requests and tokens appear in the key server's history like those of a trial.

## Local keys

When the key server has no key for the provider (`no_key`) or cannot be reached (`unreachable`, `timeout`), the Policy
Server uses the workstation's own key: the one the Client sent, or for Dream-1 the one in `DREAM_API_KEY` or
`~/.dreamlabs/credentials`. The terminal shows `local_key_used`, and nothing about that trial is reported to the key server.

A paused key or a blocked workstation gets no local key, so pausing still takes a provider out everywhere.

## When a key cannot be fetched

Without a local key to use, the trial stops with `MODEL_START_FAILED` before the robot moves. The Client shows the reason, and the Policy Server's terminal shows a
`key_fetch_failed` event with one of these:

| `reason` | Meaning |
|---|---|
| `unreachable`, `timeout` | No connection, or no answer within `timeout_s` |
| `unauthorized` | Unknown or disabled `device_id`, or the wrong secret |
| `model_not_allowed` | The model is not allowed for this workstation |
| `provider_not_allowed` | The provider's key is paused |
| `no_key` | The key server has no key for this provider |
| `clock_skew` | This machine's clock and the key server's differ too much (more than 2 minutes) |
| `rate_limited` | Too many requests; wait a minute |
| `bad_reply` | The reply was not a valid, authentic answer to this request |
| `replay`, `bad_request` | The key server rejected the request; check that both sides are up to date |
| `unknown_provider` | The model has no provider in the table above |

Logs never contain the provider key, the secret or the encrypted messages.

## Token usage

The totals come from the usage numbers in the provider's own replies. Nothing is estimated: a reply
without usage is not counted, and a trial with no counted reply sends no report.

| Path | Source |
|---|---|
| Agent and CaP-X over HTTP (Messages, Responses, Chat Completions) | `usage` in each successful reply |
| Gemini through the Antigravity CLI | `usage` in each `agy` result, including answers that were rejected and retried |
| Claude Code account login | Not reported; it does not use a central key |

- `input_tokens` excludes cached tokens, which are reported separately as cache reads and writes.
- `output_tokens` includes reasoning. xAI and Gemini count reasoning only in `total_tokens`, so output
  is `total_tokens` minus the prompt when that is larger than `completion_tokens`.
- The Antigravity CLI's documentation does not say how its counts relate. Its published examples show
  cache reads inside `input_tokens` and thinking inside `output_tokens`, and they are treated that way.
- A relay that removes or rewrites `usage` changes what is reported.

The report is sent in the background after the trial, with up to three attempts. It cannot fail or
delay a trial. If all attempts fail, the terminal shows `usage_report_failed` with the counts, and
they are missing from the key server's history. Usage and refused-call reports still waiting when the
server is stopped get three seconds. A trial cut off by a crash or a power loss is not reported.

## Refused model calls

When the provider answers a model call with 400, 401, 402, 403 or 429, the Policy Server reports it to
the key server straight away, so that an expired key or an empty account is noticed during the trial.
The key server decides whether the key is to blame. The report holds the status, the provider's error
reply, the last four characters of the key, and the provider, model, run ID and host name. The reply is
left out if it is not JSON or would make the message larger than 16 KB.

- Reports are sent in the background and do not change the model call, its retries or the trial.
- The same refusal is reported once per trial, with at most ten reports. Refusals are the same when the
  status, the provider's error code and the message match, ignoring words with digits such as waiting
  times and request IDs. An empty account is therefore reported even after a rate limit with the same code.
- The terminal shows `failure_reported`, or one `failure_report_failed` line. A key server that does not
  support these reports yet gives `failure_report_failed` with `bad_reply`; the trial is unaffected.
  Neither line contains the provider's reply or any part of the key.
  Separately, as without a key server, a model call that fails for good prints the agent's error, which
  quotes the provider's reply. Some providers include a masked form of the key in it.
- This covers the agent and CaP-X over HTTP. **Gemini through the Antigravity CLI is not covered:** `agy`
  makes the HTTP calls itself and gives no HTTP status. Claude Code logins do not use a central key.

## Security

Every message in both directions is encrypted and authenticated with AES-256-GCM under the
workstation's own key, so the connection can be plain HTTP inside a private network. Redirects and
proxy environment variables are ignored. The key stays in memory until the trial's LLM client closes;
Python cannot guarantee that it is then erased. Anyone who can read the secret file can request the
keys allowed for that workstation: if a workstation is lost, disable it on the key server.
