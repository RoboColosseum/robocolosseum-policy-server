# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Impact on stations
- Add `sagevla_a2` local HTTP `/act` model worker and VLA adapters for Bimanual YAM (`sagevla_a2_yam`), Franka/DROID (`sagevla_a2_franka` 8-D `joint_position` and `sagevla_a2_franka_eef` 7-D `cartesian_position`), and SO-101 (`sagevla_a2_so101`, `joint_frame: current`), with `raw_actions` recording evidence and example runtime configs.

### Impact on model owners
- No protocol or SDK breaking changes.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
