# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Added
- `adapter: optimist_yam` for `CMU-AIRe/Optimist` on YAM. It asks the Client for `history` and forwards it, and all camera frames as JPEG, to the model service. Release together with the matching Client.
- `adapter: praxis_yam` for `runwayml/praxis-1-yam` on YAM, served over HTTP `/act` by its own model service.

### Impact on stations
- None for other models. An older Client refuses to start an `optimist_yam` trial (`Unsupported observation_extras`).

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
