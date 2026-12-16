#!/bin/bash

# set -e

module purge
module load arch/h100
module load anaconda-py3/2024.06
conda activate eval-env

export HF_HOME=$qgz_ALL_CCFRSCRATCH/.cache/huggingface

hf download Qwen/Qwen3-32B || exit $?  # local judge for rag3_generic
hf download flowaicom/Flow-Judge-v0.1
hf download meta-llama/Llama-Guard-4-12B     # safety (gen 4 ; gated)
hf download allenai/wildguard                # safety/ WildJailbreak, safety_harmless
# hf download ToxicityPrompts/PolyGuard-Qwen # was a candidate for over-refusal/safety_harmless (French: polyguard_benign_fr)
hf download Qwen/Qwen2.5-7B-Instruct         # presupposition (scoolkid / falseqa / pcbench)

python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger_eng')" # ifbench
python -c "from spacy.cli import download; download('en_core_web_sm')"  # ifbench

python -c "from comet import download_model, load_from_checkpoint; model_path = download_model('Unbabel/wmt22-comet-da'); load_from_checkpoint(model_path)"  # translation (FLORES)
python -c "from transformers import MT5ForConditionalGeneration, AutoTokenizer; MT5ForConditionalGeneration.from_pretrained('google/metricx-24-hybrid-large-v2p6'); AutoTokenizer.from_pretrained('google/mt5-large')"  # translation (FLORES)

# lighteval/src/lighteval/tasks/extended/tiny_benchmarks/tinyBenchmarks.pkl
lighteval accelerate "model_name=gpt2" "leaderboard|gsm8k|5" --max-samples 1
