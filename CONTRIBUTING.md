# Contributing to robocolosseum-policy-server

This repository is the model side: the local runtime used on stations, the model adapters, and the SDK that model owners use to connect remote models.

## Who can contribute

Anyone. This repository is public: fork it and open a pull request. Partner labs and model owners work the same way.

Only the code owners merge into `main`. They are currently **Ethan** (`@frodobots`) and **Tan Sang** (`@sangnt1552314`). Every pull request needs approval from a code owner who is not its author, and CI must pass.

If you are adding a new model, read [`docs/ONBOARDING.md`](https://github.com/RoboColosseum/robocolosseum-policy-server/blob/main/docs/ONBOARDING.md) first. Versioning and release rules are in [`VERSIONING.md`](VERSIONING.md).

## Before you start

- **Bug fixes and small improvements:** open the PR directly.
- **New features, new robots, or anything that changes behaviour on stations:** open an issue first and describe the change. This avoids work that cannot be merged.
- **Protocol or dataset-format changes:** these affect both `robocolosseum-client` and `robocolosseum-policy-server`. Open an issue first. Plan **paired PRs** in both repositories, merged and released together (see `VERSIONING.md` §2).

## Making a change

1. Fork the repository. Create a branch named after the change, e.g. `fix/gripper-range` or `feat/isaac-yam`.
2. Keep each PR to one purpose. Separate refactoring from behaviour changes.
3. Add or update tests. Run the test suite locally (see below) before opening the PR.
4. Update the docs that your change affects. Add an entry to `CHANGELOG.md` under an **Unreleased** heading.
5. Open the PR against `main` and fill in the template.

## What reviewers check

| Area | Requirement |
|---|---|
| Tests | New behaviour has tests; the suite passes on every Python version in CI. |
| Dependencies | From PyPI, or an organisation-owned repository pinned to a commit. **Personal forks are not accepted.** No new dependency without a reason in the PR. |
| Runtime requirements | Do not raise the minimum Python version or other system requirements without discussing it first; stations are upgraded on a schedule. |
| Configs | Change example configs (`*.example`) only. Do not edit live station configs in a PR. |
| Secrets | No tokens, keys, passwords, internal hostnames or IP addresses in code, configs, tests, logs or PR text. |
| Robot safety | Changes to joint or gripper limits, step limits, jump checks or stop behaviour need a run on a real station (give the evaluation id) before merge. |
| Data | Changes that alter what is recorded, exported or uploaded must keep existing datasets readable or be released as a MAJOR version. |

## Commit messages

Write the subject in the imperative mood, under about 72 characters, e.g. `Reject chunks longer than max_horizon`. Explain *why* in the body when it is not obvious.

## Reporting bugs

Open an issue with:

- the release you run (`git describe --tags`);
- the robot and station type;
- what you did, what you expected, and what happened;
- the exact error message and relevant logs.

Remove tokens and internal addresses from logs before you paste them.

## Security issues

Do not open a public issue for vulnerabilities or leaked credentials. Contact a code owner directly.

## License

This repository does not declare a license yet. Maintainers will add a `LICENSE` file. Until then, do not assume rights beyond viewing and contributing through pull requests.

## Running the tests

```bash
python -m pip install -e '.[dev,droid]'
python -m pytest -q
```

CI also runs the `dreamlabs` and `agent` extras on Python 3.10 and 3.11. If your change touches those backends, install the matching extra (e.g. `.[dev,agent]`) and run its tests.

## Adding a model adapter

Follow [`docs/ONBOARDING.md`](docs/ONBOARDING.md) §4. In short, the PR must include the action contract, weights at a pinned revision, any constraints file the install instructions reference, unit tests, and the output of one synthetic check.
