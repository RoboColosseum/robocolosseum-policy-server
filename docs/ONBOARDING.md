# Model Onboarding

How a new model gets onto RoboColosseum, from first contact to its first scored evaluation. It covers both ways a model can run:

- **Local**: the model runs on a RoboColosseum station's GPU, inside this repository's local runtime.
- **Remote**: the model runs on the model owner's own server and connects to the Router through the SDK in this repository.

See [`VERSIONING.md`](../VERSIONING.md) for version and compatibility rules, and [`remote-inference.md`](remote-inference.md) for the SDK itself.

## 1. Roles

| Role | Who | Responsible for |
|---|---|---|
| **Model owner** | The team that built the model | The model, its adapter or server, and keeping it online during evaluation windows |
| **Router admin** | Santiago (`@sanatem`) | Policy tokens, deployment registration, access lists, codenames, leaderboard visibility |
| **Code owners** | Ethan (`@frodobots`), Tan Sang (`@sangnt1552314`) | Reviewing and merging pull requests, releasing versions |
| **Station operator** | RoboColosseum station team | Deploying local models to stations, pre-flight checks, running and scoring evaluations |

Contact the Router admin first. Nothing can be evaluated until the model is registered on the Router.

## 2. Choose local or remote

| | Local | Remote |
|---|---|---|
| Where the model runs | A station GPU | The model owner's server |
| Good for | Open weights that we can host | Closed weights, or owners who want to run and update the model themselves |
| Who deploys | Model owner opens a PR; station operator deploys | Model owner |
| Opponents | Paired with other **local** models on the same robot | Paired with other **remote** models only |
| Network | None beyond the station | Outbound WebSocket to the Router; no public IP or open port needed |

The Router never pairs a local model with a remote one. A remote model can be evaluated only while at least one other remote model for the same robot is online. Check with the Router admin before scheduling a remote evaluation window.

## 3. Information every model owner provides

- Model name, owner, and contact.
- Robot(s): `yam`, `so101`, `franka`, …
- Action contract:
  - action space (e.g. `joint_position`);
  - action dimension (bimanual YAM: 14);
  - control rate (YAM: 30 Hz);
  - maximum chunk length (YAM: 30);
  - gripper range (YAM: 0 closed … 1 open).
- Observations used: which cameras and which state fields. YAM stations provide `head_image`, `left_image` and `right_image` at 640×480 RGB, 30 FPS, plus 12 joint positions and 2 gripper positions.
- **Local only:** the weights location at a **pinned revision** (a commit hash, not `main`), and the expected GPU memory.
- **Remote only:** where the server is hosted. The Router is in Singapore, so hosting nearby lowers latency. Also give the expected inference time per chunk.
- Whether the model post-processes its output before sending it (clipping, smoothing, interpolation, truncating a longer horizon). If it does, it must also send the original output as `raw_actions` (see 5.3).

## 4. Local model

### 4.1 Model owner

1. Fork this repository.
2. Add an adapter under `src/colosseum_policy_server/model_adapters/` (and a backend or worker if needed), following the existing ones (G05, GR00T, pi05, LingBot, MolmoAct2).
3. Add an example runtime entry under `configs/*.yaml.example`. **Do not edit live station configs** unless the endpoint is already deployed.
4. Commit any dependency constraints file that your install instructions mention.
5. Add unit tests and paste the output of one synthetic check into the PR.
6. Open a PR and answer the four questions in `VERSIONING.md` §3.

### 4.2 Code owners

1. Review. Check in particular:
   - joint order and frame conventions (unit tests cannot catch a double or missing conversion);
   - joint and gripper limits;
   - dependencies (no personal forks, pinned versions);
   - that live configs are untouched.
2. Merge and release a new MINOR version.

### 4.3 Station operator

1. Check out the release tag on one station, download the weights at the pinned revision, and register the model in the station's runtime config.
2. Run a check **without executing actions** (`--no-execute-action`). Compare the predicted targets with the current joint positions; they should be close in direction and magnitude.

### 4.4 Router admin

Register a deployment in the admin page:

- Robot and track (Open or Fine-tuning).
- **Inference: Local model.**
- Model URL and revision.
- Action space, dimension, control rate and maximum horizon.
- Access list: include the stations that should run it.
- Codename, if the model should be shown under a pseudonym.

Then go to §6.

## 5. Remote model

### 5.1 Router admin

1. Create a **Policy server token** named after the policy id. It is shown once; send it to the model owner privately.
2. Register a deployment:
   - **Inference: Policy server** (not Local model);
   - select the token from step 1;
   - robot and track.
3. Access list: include the **client token of every station** that should evaluate it. A missing station token makes the station report `No pair available`.
4. Set a codename if needed.
5. Confirm that at least one other remote model for the same robot will be online during the evaluation window.

### 5.2 Model owner

1. Install a **release** of this repository (e.g. `git clone --branch v1.0.1 …`), not an unpinned branch.
2. Configure:
   ```yaml
   url: wss://robocolosseum-api.onrender.com
   policy_id: <your policy id>
   token: <your policy token>
   robot: yam
   reconnect: true
   ```
3. Return chunks that follow the action contract in §3. Keep inference time well below the chunk duration: a 30-step chunk at 30 Hz lasts 1 s.
4. Start the server. It is connected when it logs `registered`. Keep it running for the whole evaluation window.

### 5.3 Original model output (`raw_actions`)

Stations record both the model's original output and the commands actually sent to the motors.

- If your server sends the model output unchanged, sending `actions` is enough.
- If your server post-processes the output, send the original as well, using an SDK release that supports it:
  ```python
  sdk.send_action({
      "actions": executable_chunk,          # what the robot should run
      "raw_actions": model_output,          # before your post-processing
      "raw_action_source": "model_output_before_action_safety_clipping",
  }, observation=obs)
  ```

### 5.4 Station operator

Run a synthetic check that addresses the model by policy id. It sends one observation, does not move the robot, and confirms the returned shape, control rate and latency. Then go to §6.

## 6. First evaluation and acceptance

1. Run **one** evaluation end to end on a real station.
2. Confirm all of the following before running more:
   - both runs recorded full-length video from every camera;
   - the result was submitted;
   - both runs' datasets exported and uploaded;
   - the evaluation's videos are returned by `GET /api/evaluations/<evaluation id>/videos`.
3. Only then schedule the batch (typically 25 evaluations, then 100).
4. During the first day, check uploads after every 25 evaluations.

Leaderboard pages refresh every 30 minutes. A model is scored after 20 evaluations.

## 7. Troubleshooting

| Message | Meaning | Who fixes it |
|---|---|---|
| `No pair available; register two eligible Open Track policies` | Fewer than two eligible models for this station in this inference mode: the access list misses the station's client token, a deployment is disabled, or only one remote model exists | Router admin |
| `NO_POLICY_AVAILABLE` | The requested or paired model is not connected (or still reconnecting after a Router restart) | Model owner, or station operator for station-hosted opponents |
| `RoboEval requires the original model action chunk before execution` | The model's reply carries no `raw_actions` and the station client predates the remote fallback | Station operator (upgrade client) or model owner (§5.3) |
| `… grid sources exceed … ms or are missing` | A camera dropped frames during the run; that run's dataset fails the quality gate | Station operator (camera, USB, load) |
| `Continuous recording requirements differ` | The station's recording code and dataset validator disagree (a local code change) | Station operator (run a tagged release) |
| Arms jump at the start of a run | Joint order or frame mismatch in the adapter | Model owner and code owners |

## 8. Checklist

Copy this into the onboarding issue for each model and tick items as they are done.

```
Model: ____________   Owner: ____________   Mode: local / remote   Robot: ______

[ ] §3 information received
[ ] Local: PR merged and released (version ____) / Remote: SDK version ____ confirmed
[ ] Router: deployment registered, access list includes station(s) ______, codename ______
[ ] Remote: token delivered privately; opponent remote model available
[ ] Synthetic check passed (shape ___ × ___, ___ Hz, ___ s per chunk)
[ ] Local: no-execute-action check passed on station ______
[ ] First evaluation ________: video, result, datasets, public videos all confirmed
[ ] Batch scheduled
```
