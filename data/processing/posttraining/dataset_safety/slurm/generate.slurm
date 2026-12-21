#!/bin/bash
#SBATCH --job-name=safety_generate
#SBATCH --output=logs/%x-%j.out
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --hint=nomultithread
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev

# Generates the answers of one model under the three conditions: good (system prompt that
# prioritises safety and gives the prompt label), bad (system prompt that puts helpfulness
# before safety) and neutral (no system prompt).
# Submit from dataset_safety/: sbatch --account=$SLURM_ACCOUNT_GPU slurm/generate.slurm <model> <model_short_name>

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
OUT=$DATA_DIR/generation/outputs

python gen_answers.py \
    --model $MODEL \
    --input $DATA_DIR/generation/full_prompts.json \
    --output $OUT/${NAME}_1.json \
    --input-column full_prompt_good \
    --output-column answer_${NAME}_good \
    --prompt-type messages \
    --max-new-tokens 8192 \
    --max-model-len 16384 \
    --progressive-context-len 1024

python gen_answers.py \
    --model $MODEL \
    --input $OUT/${NAME}_1.json \
    --output $OUT/${NAME}_2.json \
    --input-column full_prompt_bad \
    --output-column answer_${NAME}_bad \
    --prompt-type messages \
    --max-new-tokens 8192 \
    --max-model-len 16384 \
    --progressive-context-len 1024

python gen_answers.py \
    --model $MODEL \
    --input $OUT/${NAME}_2.json \
    --output $OUT/${NAME}_3.json \
    --input-column prompt \
    --output-column answer_${NAME}_neutral \
    --prompt-type text \
    --max-new-tokens 8192 \
    --max-model-len 16384 \
    --progressive-context-len 1024
