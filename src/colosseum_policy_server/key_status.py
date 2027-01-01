"""Print, as one line of JSON, which models of a runtime config have an enabled key on the key server.

    python -m colosseum_policy_server.key_status --config configs/local-runtime.yaml

{"models": {"<name>": {"provider": "openrouter", "status": "enabled" | "paused" | "no_key"}}}, or {"error": "<reason>"}.
"models" holds the LLMs. Dream-1 and Macrocosm are listed the same way under "vla_models". When the key server cannot be reached,
"error" comes with both, and every status is "unreachable".
The eval GUI runs it, so that the Router is only offered models that can start. No key is fetched.
"""
import argparse
import asyncio
import json

from .key_client import KeyServerError, fetch_providers, is_macrocosm, is_dream, key_provider
from .local_runtime import RuntimeConfig


async def key_status(config: RuntimeConfig) -> dict:
    if config.key_server is None:
        return {'error': 'the runtime config has no key_server section'}
    active, result = {}, {}
    try:
        active = await fetch_providers(config.key_server)
    except KeyServerError as exc:
        result = {'error': str(exc)}
        if exc.code not in ('unreachable', 'timeout'):
            return result
    missing = 'unreachable' if result else 'no_key'
    models, vla_models = {}, {}
    for model in config.models.values():
        if is_dream(model) or is_macrocosm(model):
            group = vla_models
        elif model.model_type == 'llm':
            group = models
        else:
            continue
        try:
            provider = key_provider(model, config.backend_options)
        except KeyServerError:
            group[model.name] = {'provider': '', 'status': 'no_key'}
            continue
        group[model.name] = {'provider': provider,
                             'status': {True: 'enabled', False: 'paused', None: missing}[active.get(provider)]}
    return {**result, 'models': models, 'vla_models': vla_models}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True)
    try:
        result = asyncio.run(key_status(RuntimeConfig.from_yaml(parser.parse_args().config)))
    except (OSError, ValueError) as exc:
        result = {'error': str(exc)}
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
