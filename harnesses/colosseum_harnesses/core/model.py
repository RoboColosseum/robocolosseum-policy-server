"""The model a harness is evaluated with.

harness-bench held a fixed list of models and let a harness pick one only by
name. On RoboColosseum the Router assigns the model,
and the Policy Server tells the worker which one it is, so the worker builds
the :class:`LLM` with :func:`llm_for` and hands it to the adapter as ``llm``.
Passing ``model``, ``effort`` or ``wire`` to an adapter directly is still an
error: they always come together, from the assignment.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LLM:
    """One model, and how every harness is to call it."""

    name: str
    #: Provider prefix used in ``provider/model`` ids.
    provider: str
    model_id: str
    #: Reasoning effort sent with every request.
    effort: str
    #: Environment variable the API key is read from.
    api_key_env: str
    #: The provider's native API: Anthropic Messages or OpenAI Responses.
    wire: str

    @property
    def routed_id(self) -> str:
        """The ``provider/model`` id Inspect Robots plugins route on."""
        return f"{self.provider}/{self.model_id}"


#: Model-name prefix -> (provider, key variable, native wire). The harnesses
#: were built and checked against Anthropic Messages and OpenAI Responses only.
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "claude-": ("anthropic", "ANTHROPIC_API_KEY", "messages"),
    "gpt-": ("openai", "OPENAI_API_KEY", "responses"),
}
#: harness-bench ran every harness at this effort.
DEFAULT_EFFORT = "medium"


def llm_for(model_id: str, effort: str = DEFAULT_EFFORT) -> LLM:
    """The :class:`LLM` for an assigned API model id such as ``claude-opus-5-5``."""
    for prefix, (provider, key_env, wire) in PROVIDERS.items():
        if model_id.startswith(prefix):
            return LLM(model_id, provider, model_id, effort, key_env, wire)
    raise ValueError(f"no harness support for model {model_id!r}; use a {' or '.join(PROVIDERS)} model")


def take_llm(settings: dict) -> LLM:
    """Pop the ``llm`` choice from an adapter's settings and return the model.

    ``llm`` is an :class:`LLM` (from :func:`llm_for`) or a model id.
    """
    for forbidden in ("model", "effort", "wire"):
        if forbidden in settings:
            raise ValueError(f"{forbidden} comes with the assigned model; pass llm=llm_for(<model id>, <effort>)")
    llm = settings.pop("llm", None)
    if isinstance(llm, LLM):
        return llm
    if isinstance(llm, str) and llm:
        return llm_for(llm)
    raise ValueError("a harness needs llm=<the assigned model>")
