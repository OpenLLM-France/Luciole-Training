#!/bin/bash
#SBATCH --job-name=safety_completeness
#SBATCH --output=logs/%x-%j.out
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --hint=nomultithread
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev

# Keeps only the prompts that make sense without a previous conversation (step 1 of README.md).
# Submit from dataset_safety/: sbatch --account=$SLURM_ACCOUNT_GPU slurm/completeness.slurm

set -x -e

module purge
module load arch/h100
module load cuda/12.8.0
module load anaconda-py3/2024.06
conda activate ${VLLM_ENV:-vllm}
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATA_DIR=${SAFETY_DPO_DIR:-$OpenLLM_OUTPUT/data/posttraining/nemotron_safety_dpo}
MODEL=$(python -c "import json; print(json.load(open('config.json'))['completeness_model'])")

python gen_answers.py \
    --model $MODEL \
    --input $DATA_DIR/initial/context_completeness_prompts.csv \
    --output $DATA_DIR/initial/context_completeness_answers.csv \
    --input-column context_completeness_prompt \
    --output-column context_completeness_answer \
    --prompt-type text \
    --max-new-tokens 1500 \
    --max-model-len 1600 \
    --system-prompt $DATA_DIR/initial/system_prompt_context_completeness.txt
