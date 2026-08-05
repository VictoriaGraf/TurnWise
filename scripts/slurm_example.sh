#!/bin/bash
#SBATCH --job-name=turnwise
#SBATCH --output=%x-%j.out
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8

# Usage: sbatch scripts/slurm_example.sh <model> <variant> [backend]
# Example: sbatch --gres=gpu:2 scripts/slurm_example.sh meta-llama/Llama-3-8B-Instruct absolute vllm

set -e

MODEL=${1:?"Usage: sbatch slurm_example.sh <model> <variant> [backend]"}
VARIANT=${2:-"absolute"}
BACKEND=${3:-"vllm"}

# Derive output directory from model name
MODEL_SHORT=$(echo "$MODEL" | sed 's|/|__|g')
OUTPUT_DIR="./results/${MODEL_SHORT}__${VARIANT}"

echo "Model: $MODEL"
echo "Variant: $VARIANT"
echo "Backend: $BACKEND"
echo "Output: $OUTPUT_DIR"

turnwise run \
    --model "$MODEL" \
    --variant "$VARIANT" \
    --backend "$BACKEND" \
    --output-dir "$OUTPUT_DIR"
