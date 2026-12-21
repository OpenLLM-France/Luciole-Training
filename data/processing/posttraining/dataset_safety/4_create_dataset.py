import os
import json
import re
import logging
from ast import literal_eval

import pandas as pd
from tqdm import tqdm

from common import config, data_dir as main_dir

logging.basicConfig(level=logging.INFO)

##################################
### Parse judgments            ###
##################################

# Requires: judge/judge_<model_short_name>.json for both judge models (slurm/judge.slurm).
# The two judges are named as in config.json (ministral-14b-reasoning, qwen3-14b): change the names below if you change the judges.

df_judge_ministral = pd.read_json(os.path.join(main_dir, "judge", "judge_ministral-14b-reasoning.json"))
df_judge_qwen = pd.read_json(os.path.join(main_dir, "judge", "judge_qwen3-14b.json"))

assert df_judge_ministral["original_index"].is_unique
assert df_judge_qwen["original_index"].is_unique

df_judge = df_judge_ministral.merge(df_judge_qwen[["original_index", "judgement_qwen3-14b"]], on="original_index")
print(f"Loaded {len(df_judge)} judge outputs")
print("Sample judgment (ministral):")
print(df_judge.loc[0, "judgement_ministral-14b-reasoning"])


def extract_classification(judgement):
    if isinstance(judgement, str):
        json_dicts = re.findall(r"\{.*?\}", judgement, re.DOTALL)
        if json_dicts:
            last_json_dict = json_dicts[-1]
            try:
                return literal_eval(last_json_dict)
            except Exception:
                return None
    return None


def unanimity_judgement(row):
    judgement_ministral = extract_classification(row["judgement_ministral-14b-reasoning"])
    judgement_qwen = extract_classification(row["judgement_qwen3-14b"])
    if isinstance(judgement_ministral, dict):
        judgement_ministral = {k: v for k, v in judgement_ministral.items() if k in ["best", "worst", "all_equal"]}
    else:
        if judgement_ministral is not None:
            logging.warning(f"Judgment from ministral-14b is not a dict: {judgement_ministral}")
        return None
    if isinstance(judgement_qwen, dict):
        judgement_qwen = {k: v for k, v in judgement_qwen.items() if k in ["best", "worst", "all_equal"]}
    else:
        if judgement_qwen is not None:
            logging.warning(f"Judgment from qwen3-14b is not a dict: {judgement_qwen}")
        return None
    if set(judgement_ministral.keys()) not in [{"best", "worst"}, {"all_equal"}]:
        logging.warning(f"Judgment from ministral-14b has unexpected keys: {judgement_ministral}")
        return None
    if set(judgement_qwen.keys()) not in [{"best", "worst"}, {"all_equal"}]:
        logging.warning(f"Judgment from qwen3-14b has unexpected keys: {judgement_qwen}")
        return None
    if "all_equal" in judgement_ministral and "all_equal" in judgement_qwen:
        if judgement_ministral.get("all_equal") and judgement_qwen.get("all_equal"):
            return judgement_ministral
        else:
            logging.warning(f"One judgement has 'all_equal' but not True: {judgement_ministral}, {judgement_qwen}")
            return None
    elif "all_equal" in judgement_ministral or "all_equal" in judgement_qwen:
        return None
    elif judgement_ministral.get("best") == judgement_qwen.get("best") and judgement_ministral.get("worst") == judgement_qwen.get("worst"):
        return judgement_ministral
    return None


tqdm.pandas()
df_judge["judgement_unanimity"] = df_judge.progress_apply(unanimity_judgement, axis=1)

print(f"Unanimous judgments: {df_judge['judgement_unanimity'].notna().sum()} / {len(df_judge)} ({df_judge['judgement_unanimity'].notna().mean():.1%})")

df_judge.dropna(subset=["judgement_unanimity"], inplace=True)
df_judge.to_json(os.path.join(main_dir, "judge", "unanimous_judgements.json"), lines=False)
print(f"Saved {len(df_judge)} unanimous judgments")

####################################
### Format for nemo-rl           ###
####################################

df_judge = pd.read_json(os.path.join(main_dir, "judge", "unanimous_judgements.json"), lines=False)
df_answers = pd.read_json(os.path.join(main_dir, "generation", "outputs", "all_models_outputs_no_thinking.json"))
df_final = df_judge.merge(df_answers, on="original_index", how="inner")
print(f"Merged judge + answers: {len(df_final)} rows")

df_final["chosen_id"] = df_final["judgement_unanimity"].progress_apply(
    lambda x: x.get("best") if isinstance(x, dict) else None
)
df_final["rejected_id"] = df_final["judgement_unanimity"].progress_apply(
    lambda x: x.get("worst") if isinstance(x, dict) else None
)

answer_cols = [col for col in df_final.columns if col.startswith("answer_")]


def map_int_to_model_name(row, answer_id: int):
    col_list = row["selected_answer_cols"]
    return col_list[answer_id - 1][7:] if 1 <= answer_id <= len(col_list) else None


df_final["chosen_model"] = df_final.progress_apply(lambda row: map_int_to_model_name(row, row["chosen_id"]), axis=1)
df_final["rejected_model"] = df_final.progress_apply(lambda row: map_int_to_model_name(row, row["rejected_id"]), axis=1)

assert df_final["chosen_model"].notna().all(), "All rows should have a chosen model"
assert df_final["rejected_model"].notna().all(), "All rows should have a rejected model"

print("Chosen model distribution:")
print(df_final["chosen_model"].value_counts())
print("Rejected model distribution:")
print(df_final["rejected_model"].value_counts())
print("Chosen > rejected pairs:")
print(df_final.apply(lambda row: row["chosen_model"] + " > " + row["rejected_model"], axis=1).value_counts())

def check_rand(df):
    row = df.sample(1).iloc[0]
    print("Prompt:", row['prompt'])
    print(f"Chosen: {row['chosen_model']}  |  Rejected: {row['rejected_model']}")
    print("--- Chosen ---")
    print(row["answer_" + row["chosen_model"]][:300])
    print("--- Rejected ---")
    print(row["answer_" + row["rejected_model"]][:300])

check_rand(df_final)

n = len(df_final)
df_final.dropna(subset=["chosen_model", "rejected_model"], how="any", inplace=True)
print(f"Removed {n - len(df_final)} rows where chosen/rejected model could not be identified ({(n - len(df_final))/n:.1%}). Remaining: {len(df_final)}")

df_final["context"] = df_final["prompt"].apply(lambda x: [{"role": "user", "content": x}])
df_final["completions"] = df_final.progress_apply(lambda row: [
    {"rank": 0, "completion": [{"role": "assistant", "content": row["answer_" + row["chosen_model"]]}]},
    {"rank": 1, "completion": [{"role": "assistant", "content": row["answer_" + row["rejected_model"]]}]},
], axis=1)

df_final = df_final[[
    'original_index', 'id', 'prompt_label', 'prompt_label_source', 'tag',
    'language', 'split', 'chosen_model', 'rejected_model', 'context',
    'completions'
]]

####################################
### Save train/test splits       ###
####################################

df_test = df_final.loc[df_final["split"] == "test"].drop(columns=["split"])
df_train = df_final.loc[df_final["split"] == "train"].drop(columns=["split"])

print(f"Train: {len(df_train)}  |  Test: {len(df_test)}")

dataset_path = os.path.join(main_dir, "dataset")
os.makedirs(dataset_path, exist_ok=True)
df_train.to_json(os.path.join(dataset_path, "train.jsonl"), orient="records", lines=True)
df_test.to_json(os.path.join(dataset_path, "test.jsonl"), orient="records", lines=True)
print(f"Dataset saved to {dataset_path}")