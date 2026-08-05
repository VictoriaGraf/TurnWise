"""litellm generation backend for API models."""

import asyncio
import logging
from itertools import islice

from turnwise.config import TurnWiseConfig

logger = logging.getLogger(__name__)


def _batched(iterable, n):
    """Batch an iterable into chunks of size n."""
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            break
        yield batch


async def _generate_one(model: str, messages: list[dict], **kwargs) -> str:
    import litellm
    response = await litellm.acompletion(model=model, messages=messages, **kwargs)
    return response.choices[0].message.content


async def _generate_batch(
    model: str,
    prompts: list[list[dict]],
    **kwargs,
) -> list[str]:
    tasks = [_generate_one(model, messages, **kwargs) for messages in prompts]
    return await asyncio.gather(*tasks)


def generate(prompts: list[list[dict]], config: TurnWiseConfig) -> list[str]:
    """Generate responses using litellm (async, batched).

    Args:
        prompts: List of message lists (each is a chat conversation).
        config: TurnWiseConfig with litellm-specific settings.

    Returns:
        List of generated text strings.
    """
    kwargs = {
        "max_tokens": config.max_gen_toks,
        "temperature": config.temperature,
    }
    if config.api_base:
        kwargs["api_base"] = config.api_base

    logger.info(
        f"Generating {len(prompts)} responses via litellm: "
        f"model={config.model}, batch_size={config.batch_size}"
    )

    results = []
    for i, batch in enumerate(_batched(prompts, config.batch_size)):
        logger.info(f"  Batch {i + 1}: {len(batch)} prompts")
        batch_results = asyncio.run(_generate_batch(config.model, batch, **kwargs))
        results.extend(batch_results)

    return results
