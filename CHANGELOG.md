# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Added
- `harness` backend: Show-Harness, uni-robot-agent and AMP1 basic on bimanual YAM and SO-101, and ORAH on SO-101, each in its own environment and each on Claude Fable 5.2 at medium effort in the example configs. See `docs/harnesses.md`.

### Impact on stations
- None unless the station serves harness models. Those need `git submodule update --init harnesses/third_party`, bubblewrap and the setup scripts in `harnesses/scripts/`.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
