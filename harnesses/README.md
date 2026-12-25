# colosseum-harnesses

Robot agent harnesses run as workers of the Policy Server's `harness` backend:
three from harness-bench on bimanual YAM and on SO-101, and ORAH on SO-101.

The SO-101 adapters (`_showharness_so101.py`, `_amp_so101.py`, the SO-101 path
of `_uniagent_impl.py`) and the shared solver `harnesses/so101_kinematics.py`
are written here. The solver reads `assets/so101/so101.urdf`, TheRobotStudio's
`so101_new_calib.urdf` (Apache-2.0, see `assets/so101/NOTICE`), as copied by ORAH. How to install, configure and run them is in
[`docs/harnesses.md`](../docs/harnesses.md).

```
colosseum_harnesses/
  worker.py        the process the Policy Server drives (one per session)
  embodiment.py    the RoboColosseum YAM contract as an Inspect Robots embodiment
  factory.py       builds a harness by name
  station.py       camera names and I2RT station paths the adapters use
  core/            model choice (from the assignment) and API keys (from the Client)
  harnesses/       the adapters, from harness-bench
  assets/i2rt/     I2RT's YAM arm URDF and station model (MIT, see SOURCE.md there)
scripts/           setup_show_env.sh, setup_uni_env.sh, setup_amp_env.sh, setup_orah_env.sh
third_party/       show-harness, uni-robot-agent, ml-amp, orah (git submodules)
```

## Provenance

The adapters (`colosseum_harnesses/harnesses/`) and the I2RT assets are copied
from harness-bench at commit `3f04a1ee4af28345467a06d072b06071c42a1bae`
(`src/harness_bench/harnesses/`, `src/harness_bench/sim/assets/i2rt/`), and the
submodules are at the commits harness-bench pins:

| Submodule | Commit |
|---|---|
| `third_party/show-harness` | `5e2fc7af5ad4b74d004f2bf2a65f5ca221618250` |
| `third_party/uni-robot-agent` | `a60cf700a2ff2f97bc330900eaebec2a122baf9d` |
| `third_party/ml-amp` | `d887c5f2accb258a633cd6d3db308adc677a7a27` |

The YAM kinematics come from the CaP-X plugin at
`supernoooo/inspect-robots@9195825`, the commit the Policy Server's `capx` extra
pins.

Changes from harness-bench, all outside what a model sees:

- package `harness_bench` is `colosseum_harnesses`; `third_party/` is one level up;
- `core/keys.py` reads no key files: the key comes from the Client, per session;
- `core/model.py` builds the model from the assignment (any `claude-*` or `gpt-*`
  model) instead of a fixed list;
- `amp.py` offers only `amp1_basic` (`amp1_full` needs calibrated sensors);
- `station.py` keeps only the names and paths the adapters use (no simulator).

Model-facing text (prompts, tool results, proxy refusals) is unchanged, so
results can be compared with harness-bench's.

## ORAH

`colosseum_harnesses/harnesses/orah.py` and `_orah_impl.py` are written here
(not from harness-bench). ORAH itself is the submodule `third_party/orah` at
`281f209e3f96ae0277ec471eebcc2d505438ae17` (https://github.com/BY571/ORAH,
Apache-2.0), unmodified; the adapter replaces its arm and camera backends,
answers its run engine's operator steps, and runs its kernel under bubblewrap.
See [`docs/harnesses.md`](../docs/harnesses.md#orah-on-so-101).

