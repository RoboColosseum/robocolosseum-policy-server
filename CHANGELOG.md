# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Added
- Optional `key_server` section in the local runtime config. The Policy Server then fetches the LLM provider key from a central key server at the start of each LLM trial, over an AES-256-GCM encrypted exchange, instead of using the key the Client sends. It reports the trial's token totals when the trial ends, and a model call that the provider refuses at once. See [`docs/key-server.md`](docs/key-server.md).
- Dream-1 uses the key server too (provider `dream`), and a key that Dream refuses is reported to it.
- When the key server has no key or cannot be reached, the workstation's own key is used. A paused key or a blocked workstation still stops the trial.
- `python -m colosseum_policy_server.key_status` lists which configured LLMs have an enabled key on the key server.
- `adapter: optimist_yam` for `CMU-AIRe/Optimist` on YAM. It asks the Client for `history` and forwards it, and all camera frames as JPEG, to the model service. Release together with the matching Client.
- `adapter: praxis_yam` for `runwayml/praxis-1-yam` on YAM, served over HTTP `/act` by its own model service.
- `reasoning_summary` (`auto`, `concise`, `detailed` or `false`) asks OpenAI for a readable summary of GPT's reasoning, which it otherwise returns encrypted. The default is `auto` with `wire_capture: true` and off without it. See [`docs/inspect-agent.md`](docs/inspect-agent.md).

### Changed
- Inference failures report where they happened (`MODEL_UPLOAD_TIMEOUT`, `MODEL_ACTIONS_REJECTED`, ...; see the README) instead of `INFERENCE_FAILED: Local inference failed`.
- `policy_server_relay.py` never sends a timed-out request again, drops a request when the runtime stops waiting, and serves requests in parallel, so one timeout no longer causes the next.
- `policy_server_relay.py` tries again when the network drops a new connection, for up to 60 seconds (`--connect-timeout`), so a short dropout no longer ends a run. The runtime also tells the relay about `http_timeout_seconds`, so the relay reports the cause before that limit.
- Runtime and relay logs carry timestamps and a shared request ID; the relay logs connect, upload and response times.
- `configs/local-runtime-so101.yaml` is now `configs/local-runtime-so101-remote.yaml.example`. Live `configs/local-runtime*.yaml` files and dated backups are ignored by git.
- LLM sessions refuse a `wire_capture` that is not `true` or `false`. It stays off by default.

### Dependencies
- `cryptography` (>=43), for AES-256-GCM. The Python standard library has no authenticated encryption.

### Impact on stations
- Inference failures: Restart the relays and the runtime to use this. No config changes.
- Relay retry: with `http_timeout_seconds: 30`, retries stop after about 29 seconds. Raise it, below the Client's `deadline_ms`, to use the full 60.
- Key server: none without a `key_server` section, apart from installing the new dependency. With it, a trial does not start if the key server cannot be reached or refuses the request.
- SO-101 stations: copy `configs/local-runtime-so101.yaml` elsewhere before you update, then put it back. The update removes the tracked file.
- Optimist: none for other models. An older Client refuses to start an `optimist_yam` trial (`Unsupported observation_extras`).
- LLM logs: with `wire_capture: true`, GPT calls to OpenAI also request a reasoning summary; set `reasoning_summary: false` to keep them as before.

### Impact on model owners
- None. The new dependency is installed with the SDK.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
