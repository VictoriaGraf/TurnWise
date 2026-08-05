"""Dataset loading from HuggingFace Hub."""

import json
import logging
from pathlib import Path

import datasets as hf_datasets

from .config import TurnWiseConfig

logger = logging.getLogger(__name__)


def load_dataset(config: TurnWiseConfig) -> list[dict]:
    """Load evaluation dataset from HuggingFace Hub."""
    logger.info(f"Loading dataset: {config.dataset_path} (subset: {config.dataset_name})")
    ds = hf_datasets.load_dataset(
        config.dataset_path,
        config.dataset_name,
        split="eval",
    )
    docs = []
    for i, row in enumerate(ds):
        doc = dict(row)
        doc["index"] = i
        docs.append(doc)
    logger.info(f"Loaded {len(docs)} examples")
    return docs


def save_generations(docs: list[dict], output_dir: str) -> str:
    """Save generated docs to JSON. Returns the file path."""
    path = Path(output_dir) / "generations.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(docs, f, indent=2, default=str)
    logger.info(f"Saved {len(docs)} generations to {path}")
    return str(path)


def load_generations(path: str) -> list[dict]:
    """Load previously saved generations."""
    with open(path) as f:
        docs = json.load(f)
    logger.info(f"Loaded {len(docs)} generations from {path}")
    return docs
