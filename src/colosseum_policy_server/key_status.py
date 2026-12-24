"""Print, as one line of JSON, which LLMs of a runtime config have an enabled key on the key server.

    python -m colosseum_policy_server.key_status --config configs/local-runtime.yaml

{"models": {"<name>": {"provider": "openrouter", "status": "enabled" | "paused" | "no_key"}}}, or {"error": "<reason>"}.
The eval GUI runs it, so that the Router is only offered models that can start. No key is fetched.
"""
import argparse
import asyncio
import json

from .key_client import KeyServerError, fetch_providers, key_provider
from .local_runtime import RuntimeConfig


async def key_status(config: RuntimeConfig) -> dict:
    if config.key_server is None:
        return {'error': 'the runtime config has no key_server section'}
    try:
        active = await fetch_providers(config.key_server)
    except KeyServerError as exc:
        return {'error': str(exc)}
    models = {}
    for model in config.models.values():
        if model.model_type != 'llm':
            continue
        try:
            provider = key_provider(model, config.backend_options)
        except KeyServerError:
            models[model.name] = {'provider': '', 'status': 'no_key'}
            continue
        models[model.name] = {'provider': provider,
                              'status': {True: 'enabled', False: 'paused', None: 'no_key'}[active.get(provider)]}
    return {'models': models}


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
