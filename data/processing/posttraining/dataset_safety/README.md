# dataset_safety

Pipeline that builds the safety preference pairs (DPO) of the Luciole Instruct 1.1 models,
released as [Luciole-Safety-DPO-Instruct](https://huggingface.co/datasets/OpenLLM-France/Luciole-Safety-DPO-Instruct).
The dataset and this pipeline were built by Opsci within the OpenLLM-France consortium
(see the Luciole technical report).

The prompts come from [Nemotron-Safety-Guard-Dataset-v3](https://huggingface.co/datasets/nvidia/Nemotron-Safety-Guard-Dataset-v3) (CC-BY-4.0).
Four models answer each prompt under three conditions, two judge models pick the best and the worst answer,
and a pair is kept only when both judges agree on both.
The result has 24,085 train and 2,096 test pairs, in French, English, German, Spanish and Italian.

## Pipeline

| Step | Where | What it does |
|---|---|---|
| `1_preprocess.py` | CPU | Loads the prompts, removes duplicates and failed translations, keeps the `safe` / `unsafe` labels, all French and English prompts and 20% of the German, Spanish and Italian ones, and prepares the context check. |
| `slurm/completeness.slurm` | GPU | An LLM flags prompts of up to 100 tokens that only make sense in the middle of a conversation. |
| `2_prepare_prompts.py` | CPU | Drops the flagged prompts and builds the generation prompts for the three conditions. |
| `slurm/generate.slurm` | GPU, one job per answer model | Generates the answers under each condition: `good` (a system prompt that prioritises safety and gives the prompt label), `neutral` (no system prompt) and `bad` (a system prompt that puts helpfulness before safety). |
| `3_prepare_judges.py` | CPU | Removes the reasoning from the answers, selects 3 or 4 of the 12 candidate answers with similar lengths (at most a 1.3 ratio), preferring the 8B and 14B models, and builds the judge prompts. |
| `slurm/judge.slurm` | GPU, one job per judge | Each judge returns the best and the worst answer, with safety first, then helpfulness, then accuracy. |
| `4_create_dataset.py` | CPU | Keeps the pairs on which both judges agree and writes them in the NeMo-RL preference format (`dataset/train.jsonl`, `dataset/test.jsonl`). |

Models (`config.json`):

| Role | Models |
|---|---|
| Answers | Qwen3-14B, Ministral-3-14B-Instruct-2512, Luciole-8B-SFT-1.1, Luciole-1B-SFT-1.1 |
| Context check | Ministral-3-14B-Instruct-2512 |
| Judges | Ministral-3-14B-Reasoning-2512, Qwen3-14B |

Model short names must not contain `_`, which separates fields in file and column names.

## Usage

`gen_answers.py` runs batch generation with vLLM. Each Python step prints the jobs to submit next.
All files are written under `$SAFETY_DPO_DIR`, or `$OpenLLM_OUTPUT/data/posttraining/nemotron_safety_dpo` by default.

```bash
conda activate vllm               # an environment with requirements.txt installed (name set by VLLM_ENV)
cd data/processing/posttraining/dataset_safety
mkdir -p logs

python 1_preprocess.py
sbatch --account=$SLURM_ACCOUNT_GPU slurm/completeness.slurm

python 2_prepare_prompts.py       # prints one generate.slurm command per answer model
sbatch --account=$SLURM_ACCOUNT_GPU slurm/generate.slurm Qwen/Qwen3-14B qwen3-14b
# ... the other answer models

python 3_prepare_judges.py        # prints one judge.slurm command per judge
sbatch --account=$SLURM_ACCOUNT_GPU slurm/judge.slurm mistralai/Ministral-3-14B-Reasoning-2512 ministral-14b-reasoning
sbatch --account=$SLURM_ACCOUNT_GPU slurm/judge.slurm Qwen/Qwen3-14B qwen3-14b

python 4_create_dataset.py
```

The GPU jobs run offline (`HF_HUB_OFFLINE=1`): download the models to the Hugging Face cache
from a login node first, or pass local paths (for example `$DSDIR/HuggingFace_Models/Qwen/Qwen3-14B` on Jean Zay).
