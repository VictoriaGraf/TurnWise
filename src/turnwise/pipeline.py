"""Pipeline orchestration: generate -> evaluate."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import TurnWiseConfig
from .data import load_dataset, load_generations, save_generations
from .evaluate import prepare_alpaca_eval_inputs, run_evaluation
from .generate import generate

logger = logging.getLogger(__name__)


def _save_results(
    aggregate: dict,
    per_instance: list,
    config: TurnWiseConfig,
) -> None:
    """Save evaluation results to output_dir."""
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = {
        "model": config.model,
        "variant": config.variant,
        "metrics": aggregate,
        "num_examples": len(per_instance),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(out / "annotations.json", "w") as f:
        json.dump(per_instance, f, indent=2)

    with open(out / "config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)

    logger.info(f"Results saved to {out}")


def run_generate(config: TurnWiseConfig) -> list[dict]:
    """Load dataset and generate model responses."""
    docs = load_dataset(config)
    docs = generate(docs, config)
    save_generations(docs, config.output_dir)
    return docs


def run_evaluate(config: TurnWiseConfig) -> dict:
    """Evaluate pre-existing generations."""
    if not config.generations_file:
        raise ValueError("generations_file must be set for evaluate-only mode")
    docs = load_generations(config.generations_file)
    model_outputs, reference_outputs = prepare_alpaca_eval_inputs(docs, config)
    aggregate, per_instance = run_evaluation(model_outputs, reference_outputs, config)
    _save_results(aggregate, per_instance, config)
    _print_results(aggregate, config)
    return aggregate


def run(config: TurnWiseConfig) -> dict:
    """Full pipeline: generate + evaluate."""
    docs = run_generate(config)
    config.generations_file = os.path.join(config.output_dir, "generations.json")
    return run_evaluate(config)


def _print_results(aggregate: dict, config: TurnWiseConfig) -> None:
    """Print a summary of results."""
    print(f"\n{'=' * 50}")
    print(f"TurnWise Results: {config.variant}")
    print(f"Model: {config.model}")
    print(f"{'=' * 50}")
    for key, value in aggregate.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print(f"{'=' * 50}\n")
