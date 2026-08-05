"""CLI entry point for TurnWise."""

import logging

import click

from .config import VARIANTS, TurnWiseConfig


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# Common options shared across commands
_common_options = [
    click.option("--variant", type=click.Choice(list(VARIANTS.keys())), default="absolute", help="Task variant"),
    click.option("--output-dir", default="./results", help="Output directory"),
    click.option("--config", "config_file", type=click.Path(exists=True), default=None, help="YAML config file"),
    click.option("--verbose", is_flag=True, help="Enable debug logging"),
]

_model_options = [
    click.option("--model", required=True, help="Model name or HuggingFace path"),
    click.option("--backend", type=click.Choice(["vllm", "litellm"]), default="vllm", help="Generation backend"),
    click.option("--max-gen-toks", type=int, default=None, help="Max generation tokens"),
    click.option("--temperature", type=float, default=None, help="Sampling temperature"),
    click.option("--tensor-parallel-size", type=int, default=None, help="vLLM tensor parallelism"),
    click.option("--gpu-memory-utilization", type=float, default=None, help="vLLM GPU memory utilization"),
    click.option("--max-model-len", type=int, default=None, help="vLLM max model length"),
    click.option("--api-base", default=None, help="litellm API base URL"),
    click.option("--batch-size", type=int, default=None, help="litellm batch size"),
]

_eval_options = [
    click.option("--annotator", default=None, help="AlpacaEval annotator config"),
    click.option("--no-length-control", is_flag=True, default=None, help="Disable length-controlled winrate"),
    click.option("--caching-path", default=None, help="AlpacaEval annotation cache path"),
    click.option("--retries", type=int, default=None, help="Number of retries on API errors"),
]


def _apply_options(options):
    """Decorator to apply a list of click options."""
    def decorator(func):
        for opt in reversed(options):
            func = opt(func)
        return func
    return decorator


def _build_config(config_file, **kwargs) -> TurnWiseConfig:
    """Build config from optional YAML file + CLI overrides."""
    # Map CLI arg names (with dashes) to config field names (with underscores)
    mapped = {}
    for k, v in kwargs.items():
        key = k.replace("-", "_")
        if v is not None:
            mapped[key] = v
    if config_file:
        return TurnWiseConfig.from_yaml(config_file, **mapped)
    return TurnWiseConfig.from_cli(**mapped)


@click.group()
@click.version_option()
def main():
    """TurnWise: Multi-turn evaluation with pairwise comparison."""
    pass


@main.command()
@_apply_options(_common_options + _model_options)
def generate(verbose, config_file, **kwargs):
    """Generate model responses (no evaluation)."""
    _setup_logging(verbose)
    from .pipeline import run_generate
    config = _build_config(config_file, **kwargs)
    run_generate(config)


@main.command()
@_apply_options(_common_options + _eval_options)
@click.option("--generations-file", required=True, help="Path to generations.json")
@click.option("--model", default="unknown", help="Model name (for labeling results)")
def evaluate(verbose, config_file, **kwargs):
    """Evaluate pre-existing generations."""
    _setup_logging(verbose)
    from .pipeline import run_evaluate
    config = _build_config(config_file, **kwargs)
    run_evaluate(config)


@main.command()
@_apply_options(_common_options + _model_options + _eval_options)
def run(verbose, config_file, **kwargs):
    """Full pipeline: generate + evaluate."""
    _setup_logging(verbose)
    from .pipeline import run
    config = _build_config(config_file, **kwargs)
    run(config)


if __name__ == "__main__":
    main()
