# TurnWiseEval

Code for the TurnWiseEval benchmark from **TurnWise: The Gap between Single- and Multi-turn Language Model Capabilities**. TurnWiseEval is a benchmark for evaluating LM multi-turn conversational ability via pairwise comparison of multi-turn conversation responses to equivalent single-turn settings.

## Installation

```bash
pip install -e .

# With vLLM backend (for local model inference)
pip install -e ".[vllm]"

# With litellm backend (for API models)
pip install -e ".[litellm]"
```

Requires `OPENAI_API_KEY` set in environment (for the GPT-4.1 judge).

## Quick Start

```bash
# Full pipeline: generate responses + evaluate with judge
turnwise run --model meta-llama/Llama-3-8B-Instruct --variant absolute --backend vllm

# Generate only (no evaluation)
turnwise generate --model meta-llama/Llama-3-8B-Instruct --variant absolute --backend vllm --output-dir ./results/

# Evaluate existing generations
turnwise evaluate --generations-file ./results/generations.json --variant absolute
```

## Benchmark Settings

TurnWiseEval has two primary comparison settings, **TurnWiseEval-Absolute** (TW-A) and **TurnWiseEval-Self** (TW-S).

- **TurnWiseEval-Absolute**: Measures absolute multi-turn conversational ability by comparing model responses to multi-turn conversations against GPT-4 reference responses to equivalent single-turn settings. 
- **TurnWiseEval-Self**: Measures the difference in conversational ability relative to a model's own single-turn response quality. TW-S uses the same dataset as TW-A but generates two responses from the model per example — one with full conversational context (multi-turn) and one without (single-turn).

Both TW-A and TW-S have weak-context variants used for the ablation of context response quality. These variants use GPT-3.5-generated assistant turns in the conversation history instead of GPT-4 to test robustness to lower-quality context.

| Variant | Description | Dataset | Compare to | Primary Metric |
|---|----|---|---|---|
| `absolute` | **TW-A** measures absolute multi-turn response quality | `VGraf/TurnWiseEval` | GPT-4 reference | `length_controlled_winrate` |
| `self` | **TW-S** measures multi-turn ability relative to the model's own single-turn responses | `VGraf/TurnWiseEval` | Self (single-turn) | `discrete_win_rate` |
| `absolute-weak` | Ablation of context response quality | `VGraf/TurnWiseEval_weak-context` | GPT-4 reference | `length_controlled_winrate` |
| `self-weak` | Ablation of context response quality | `VGraf/TurnWiseEval_weak-context` | Self (single-turn) | `discrete_win_rate` |

## Backends

### vLLM (local models)

```bash
turnwise run --model meta-llama/Llama-3-8B-Instruct --backend vllm \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 16384
```

### litellm (API models)

```bash
turnwise run --model gpt-4o --backend litellm --batch-size 64
turnwise run --model claude-3-5-sonnet-20241022 --backend litellm
```

Custom API endpoints:

```bash
turnwise run --model my-model --backend litellm --api-base http://localhost:8000/v1
```

## SLURM

Example SLURM script for GPU jobs:

```bash
#!/bin/bash
#SBATCH --job-name=turnwise
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00

source /path/to/venv/bin/activate
export OPENAI_API_KEY="..."
export VLLM_USE_FLASHINFER_SAMPLER=0  # if nvcc is not available on compute nodes

turnwise run \
    --model my-model \
    --variant absolute \
    --backend vllm \
    --max-model-len 32768 \
    --output-dir /output/path/
```

## Output

Each run produces:

```
output_dir/
├── config.json         # Full resolved config
├── generations.json    # Model outputs + conversation context
├── results.json        # Aggregate metrics
└── annotations.json    # Per-instance judge annotations
```

## CLI Options

```
turnwise run --help
turnwise generate --help
turnwise evaluate --help
```

Some important options:

| Option | Commands | Default | Description |
|---|---|---|---|
| `--variant` | all | `absolute` | Task variant (see table above) |
| `--model` | generate, run | required | Model name or HuggingFace path |
| `--backend` | generate, run | `vllm` | `vllm` or `litellm` |
| `--generations-file` | evaluate | required | Path to existing generations.json |
| `--output-dir` | all | `./results` | Output directory |
| `--temperature` | generate, run | `0.0` | Sampling temperature |
| `--retries` | evaluate, run | `3` | Retries on judge API errors |
| `--config` | all | none | YAML config file (CLI flags override) |
