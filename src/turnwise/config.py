"""Configuration for TurnWise evaluation."""

from dataclasses import dataclass, field, fields
from typing import Optional

import yaml


VARIANTS = {
    "absolute": {
        "dataset_path": "VGraf/TurnWiseEval",
        "compare_to": "gpt",
    },
    "absolute-weak": {
        "dataset_path": "VGraf/TurnWiseEval_weak-context",
        "compare_to": "gpt",
    },
    "self": {
        "dataset_path": "VGraf/TurnWiseEval",
        "compare_to": "self",
    },
    "self-weak": {
        "dataset_path": "VGraf/TurnWiseEval_weak-context",
        "compare_to": "self",
    },
}


@dataclass
class TurnWiseConfig:
    # Task
    variant: str = "absolute"
    dataset_path: str = ""
    dataset_name: str = "default"

    # Model
    model: str = ""
    backend: str = "vllm"  # "vllm" or "litellm"

    # Generation
    max_gen_toks: int = 8192
    temperature: float = 0.0

    # Evaluation (version 3 = GPT-4.1 judge)
    annotator: str = "weighted_alpaca_eval_gpt4.1"
    compare_to: str = "gpt"  # "gpt" or "self"
    no_length_control: bool = False
    caching_path: Optional[str] = None
    retries: int = 3

    # vLLM-specific
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None

    # litellm-specific
    api_base: Optional[str] = None
    batch_size: int = 64

    # I/O
    output_dir: str = "./results"
    generations_file: Optional[str] = None

    def __post_init__(self):
        self._apply_variant_defaults()

    def _apply_variant_defaults(self):
        """Apply variant-specific defaults for fields not explicitly set."""
        if self.variant not in VARIANTS:
            raise ValueError(
                f"Unknown variant '{self.variant}'. Choose from: {list(VARIANTS.keys())}"
            )
        defaults = VARIANTS[self.variant]
        if not self.dataset_path:
            self.dataset_path = defaults["dataset_path"]
        if self.compare_to == "gpt":
            self.compare_to = defaults["compare_to"]

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "TurnWiseConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)

    @classmethod
    def from_cli(cls, **kwargs) -> "TurnWiseConfig":
        """Create config from CLI kwargs, filtering out None values."""
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in kwargs.items() if v is not None and k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
