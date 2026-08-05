"""vLLM generation backend for local models."""

import logging

from turnwise.config import TurnWiseConfig

logger = logging.getLogger(__name__)

# Module-level cache so the model is loaded once across multiple generate() calls
_cached_llm = None
_cached_model_name = None


def _get_llm(config: TurnWiseConfig):
    """Get or create a cached vLLM LLM instance."""
    global _cached_llm, _cached_model_name

    if _cached_llm is not None and _cached_model_name == config.model:
        return _cached_llm

    from vllm import LLM

    logger.info(
        f"Initializing vLLM: model={config.model}, "
        f"tp={config.tensor_parallel_size}, "
        f"max_model_len={config.max_model_len}"
    )
    llm_kwargs = {
        "model": config.model,
        "tensor_parallel_size": config.tensor_parallel_size,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "enforce_eager": True,
    }
    if config.max_model_len is not None:
        llm_kwargs["max_model_len"] = config.max_model_len

    _cached_llm = LLM(**llm_kwargs)
    _cached_model_name = config.model
    return _cached_llm


def generate(prompts: list[list[dict]], config: TurnWiseConfig) -> list[str]:
    """Generate responses using vLLM.

    Args:
        prompts: List of message lists (each is a chat conversation).
        config: TurnWiseConfig with vLLM-specific settings.

    Returns:
        List of generated text strings.
    """
    from vllm import SamplingParams

    llm = _get_llm(config)
    tokenizer = llm.get_tokenizer()

    max_model_len = config.max_model_len or llm.llm_engine.model_config.max_model_len

    formatted_prompts = []
    skipped_indices = set()
    for i, messages in enumerate(prompts):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        token_count = len(tokenizer.encode(text))
        if token_count >= max_model_len:
            logger.warning(
                f"Prompt {i} too long ({token_count} tokens >= {max_model_len}), skipping"
            )
            skipped_indices.add(i)
            formatted_prompts.append(None)
        else:
            formatted_prompts.append(text)

    valid_prompts = [p for p in formatted_prompts if p is not None]

    sampling_params = SamplingParams(
        max_tokens=config.max_gen_toks,
        temperature=config.temperature,
    )

    logger.info(f"Generating {len(valid_prompts)} responses (skipped {len(skipped_indices)})...")
    outputs = llm.generate(valid_prompts, sampling_params)

    # Reconstruct full results list with empty strings for skipped prompts
    results = []
    output_iter = iter(outputs)
    for i in range(len(prompts)):
        if i in skipped_indices:
            results.append("")
        else:
            results.append(next(output_iter).outputs[0].text)
    return results
