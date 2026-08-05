"""AlpacaEval judging wrapper and metric extraction."""

import logging
import math
import os
import time

from alpaca_eval import evaluate as alpaca_evaluate
from openai._exceptions import OpenAIError

from .config import TurnWiseConfig

logger = logging.getLogger(__name__)

AGGREGATE_METRICS = [
    "standard_error",
    "avg_length",
    "n_wins",
    "n_draws",
    "discrete_win_rate",
    "length_controlled_winrate",
    "lc_standard_error",
]

AGGREGATE_METRICS_NO_LC = [
    "standard_error",
    "avg_length",
    "n_wins",
    "n_draws",
    "discrete_win_rate",
]

MODEL_NAME = "EVAL_MODEL"


def prepare_alpaca_eval_inputs(
    docs: list[dict], config: TurnWiseConfig
) -> tuple[list[dict], list[dict]]:
    """Prepare model_outputs and reference_outputs for alpaca_eval."""
    if config.compare_to == "self":
        return _prepare_self_compare(docs, config)
    else:
        return _prepare_gpt_compare(docs, config)


def _prepare_gpt_compare(
    docs: list[dict], config: TurnWiseConfig
) -> tuple[list[dict], list[dict]]:
    """Prepare inputs for comparison against GPT reference outputs."""
    model_outputs = []
    reference_outputs = []

    for doc in docs:
        instruction = doc["instruction"]

        model_outputs.append({
            "output": doc["model_output"],
            "instruction": instruction,
            "generator": MODEL_NAME,
            "dataset": doc.get("dataset", "turnwise"),
        })

        ref = {
            "instruction": instruction,
            "output": doc["output"],
            "dataset": doc.get("dataset", "turnwise"),
            "generator": doc.get("generator", "reference"),
        }
        reference_outputs.append(ref)

    return model_outputs, reference_outputs


def _prepare_self_compare(
    docs: list[dict], config: TurnWiseConfig
) -> tuple[list[dict], list[dict]]:
    """Prepare inputs for self-comparison (multi-turn vs single-turn).

    Each doc has both 'model_output' (multi-turn, with conversation context)
    and 'model_output_single_turn' (same instruction, no context).
    The judge compares multi-turn (model) vs single-turn (reference).
    """
    model_outputs = []
    reference_outputs = []

    for doc in docs:
        instruction = doc["instruction"]

        model_outputs.append({
            "output": doc["model_output"],
            "instruction": instruction,
            "generator": MODEL_NAME,
            "dataset": doc.get("dataset", "turnwise"),
        })
        reference_outputs.append({
            "instruction": instruction,
            "output": doc["model_output_single_turn"],
            "dataset": doc.get("dataset", "turnwise"),
            "generator": "reference",
        })

    return model_outputs, reference_outputs


def run_evaluation(
    model_outputs: list[dict],
    reference_outputs: list[dict],
    config: TurnWiseConfig,
) -> tuple[dict, list]:
    """Call alpaca_eval.evaluate() with retry logic.

    Returns (aggregate_metrics, per_instance_metrics).
    """
    if config.no_length_control:
        os.environ["IS_ALPACA_EVAL_2"] = "False"

    logger.info(
        f"Running evaluation: {len(model_outputs)} examples, "
        f"annotator={config.annotator}"
    )

    last_error = None
    for attempt in range(config.retries):
        try:
            df_leaderboard, annotations = alpaca_evaluate(
                model_outputs=model_outputs,
                reference_outputs=reference_outputs,
                annotators_config=config.annotator,
                output_path=None,
                is_return_instead_of_print=True,
                precomputed_leaderboard=None,
                is_cache_leaderboard=False,
                caching_path=config.caching_path,
            )
            scores = df_leaderboard.to_dict()
            break
        except OpenAIError as e:
            last_error = e
            delay = 2 ** attempt
            logger.warning(
                f"OpenAI error (attempt {attempt + 1}/{config.retries}): {e}. "
                f"Retrying in {delay}s..."
            )
            time.sleep(delay)
    else:
        raise RuntimeError(
            f"Failed after {config.retries} retries. Last error: {last_error}"
        )

    return _extract_metrics(scores, annotations, config)


def _extract_metrics(
    scores: dict, annotations: list, config: TurnWiseConfig
) -> tuple[dict, list]:
    """Extract aggregate and per-instance metrics."""
    metrics_keys = AGGREGATE_METRICS_NO_LC if config.no_length_control else AGGREGATE_METRICS
    aggregate = {k: scores[k][MODEL_NAME] for k in metrics_keys}

    per_instance = []
    total_price = 0.0

    for annotation in annotations:
        instance = {"preference": annotation.get("preference")}

        # Handle alpaca_eval API key name changes
        if "preference_time_per_example" in annotation:
            t = annotation["preference_time_per_example"]
        else:
            t = annotation.get("time_per_example", 0)
        if not isinstance(t, (int, float)) or math.isnan(t):
            t = 0
        instance["time_per_example"] = t

        if "preference_price_per_example" in annotation:
            p = annotation["preference_price_per_example"]
        else:
            p = annotation.get("price_per_example", 0)
        if not isinstance(p, (int, float)) or math.isnan(p):
            p = 0
        total_price += p

        per_instance.append(instance)

    aggregate["total_price"] = total_price
    return aggregate, per_instance
