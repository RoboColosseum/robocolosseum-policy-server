"""Load an example runtime config on a machine that is not a station."""
import tempfile
from pathlib import Path

import yaml

from colosseum_policy_server.local_runtime import RuntimeConfig


def load_example(path):
    """The example without its key_server section, whose secret file exists only on a station."""
    raw = yaml.safe_load(Path(path).read_text())
    raw.pop('key_server', None)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / 'runtime.yaml'
        copy.write_text(yaml.safe_dump(raw))
        return RuntimeConfig.from_yaml(copy)
