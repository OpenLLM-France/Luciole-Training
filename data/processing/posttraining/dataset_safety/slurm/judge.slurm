#!/bin/bash
#SBATCH --job-name=safety_judge
#SBATCH --output=logs/%x-%j.out
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --hint=nomultithread
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev

# Asks one judge model for the best and worst answer of each candidate set.
# Submit from dataset_safety/: sbatch --account=$SLURM_ACCOUNT_GPU slurm/judge.slurm <model> <model_short_name>

set -x -e

MODEL=$1
NAME=$2  # no "_" in the short name

module purge
module load arch/h100
module load cuda/12.8.0
module load anaconda-py3/2024.06
conda activate ${VLLM_ENV:-vllm}
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATA_DIR=${SAFETY_DPO_DIR:-$OpenLLM_OUTPUT/data/posttraining/nemotron_safety_dpo}

python gen_answers.py \
    --model $MODEL \
    --input $DATA_DIR/judge/judge_prompts.json \
    --output $DATA_DIR/judge/judge_${NAME}.json \
    --input-column judge_prompt \
    --output-column judgement_${NAME} \
    --prompt-type text \
    --max-new-tokens 8192 \
    --max-model-len 16384 \
    --progressive-context-len 1024 \
    --system-prompt $DATA_DIR/judge/system_prompt_judge_reasoning.txt
