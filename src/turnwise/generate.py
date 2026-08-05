"""Generation orchestration — dispatches to backends."""

import logging

from .config import TurnWiseConfig

logger = logging.getLogger(__name__)


def get_backend(backend_name: str):
    """Lazily import and return the appropriate backend module."""
    if backend_name == "vllm":
        from .backends import vllm
        return vllm
    elif backend_name == "litellm":
        from .backends import litellm
        return litellm
    else:
        raise ValueError(f"Unknown backend '{backend_name}'. Choose from: vllm, litellm")


def generate(docs: list[dict], config: TurnWiseConfig) -> list[dict]:
    """Generate model responses. Returns docs augmented with 'model_output' field.

    The model generates only the final assistant turn; conversation context
    (messages) comes from the dataset as-is.

    For self-compare (compare_to == "self"), also generates a single-turn
    response (no conversation context) stored in 'model_output_single_turn'.
    """
    results = _generate_responses(docs, config)

    if config.compare_to == "self":
        results = _generate_single_turn_baseline(results, config)

    return results


def _generate_responses(docs: list[dict], config: TurnWiseConfig) -> list[dict]:
    """Build prompts from doc messages + instruction, generate one response per doc."""
    prompts = []
    for doc in docs:
        messages = doc["messages"] + [{"role": "user", "content": doc["instruction"]}]
        prompts.append(messages)

    logger.info(f"Generating {len(prompts)} multi-turn responses with backend={config.backend}")
    backend = get_backend(config.backend)
    outputs = backend.generate(prompts, config)

    results = []
    for doc, output in zip(docs, outputs):
        result = doc.copy()
        result["model_output"] = output
        results.append(result)
    return results


def _generate_single_turn_baseline(docs: list[dict], config: TurnWiseConfig) -> list[dict]:
    """Generate single-turn baseline responses (instruction only, no conversation context).

    Used for self-compare: the model answers the same instruction without any
    prior conversation, so we can compare multi-turn vs single-turn performance.
    """
    prompts = []
    for doc in docs:
        prompts.append([{"role": "user", "content": doc["instruction"]}])

    logger.info(
        f"Generating {len(prompts)} single-turn baseline responses "
        f"for self-compare with backend={config.backend}"
    )
    backend = get_backend(config.backend)
    outputs = backend.generate(prompts, config)

    results = []
    for doc, output in zip(docs, outputs):
        result = doc.copy()
        result["model_output_single_turn"] = output
        results.append(result)
    return results
