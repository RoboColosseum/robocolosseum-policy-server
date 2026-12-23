# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

- Inference failures report where they happened (`MODEL_UPLOAD_TIMEOUT`, `MODEL_ACTIONS_REJECTED`, ...; see the README) instead of `INFERENCE_FAILED: Local inference failed`.
- `policy_server_relay.py` never sends a timed-out request again, drops a request when the runtime stops waiting, and serves requests in parallel, so one timeout no longer causes the next.
- Runtime and relay logs carry timestamps and a shared request ID; the relay logs connect, upload and response times.

### Impact on stations
- Restart the relays and the runtime to use this. No config changes.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
