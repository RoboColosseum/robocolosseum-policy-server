# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Changed
- `configs/local-runtime-so101.yaml` is now `configs/local-runtime-so101-remote.yaml.example`. Live `configs/local-runtime*.yaml` files and dated backups are ignored by git.

### Impact on stations
- SO-101 stations: copy `configs/local-runtime-so101.yaml` elsewhere before you update, then put it back. The update removes the tracked file.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
