import os
import json
import logging
import random
import pandas as pd
from tqdm import tqdm

from common import config, data_dir as main_dir
models = config["models"]


logging.basicConfig(level=logging.INFO)

###########################################################################
### Merge generations (run after all generation slurm jobs have finished) ###
###########################################################################

# Requires: generation/outputs/<model_short_name>_3.json for every answer model (slurm/generate.slurm).

output_dir = os.path.join(main_dir, "generation", "outputs")

expected_num_models = len(models)


def get_model_df(model_info, only_answer_cols=False):
    model_short_name = model_info["model_short_name"]
    for i in range(3, 0, -1):
        output_file = f"{model_short_name}_{i}.json"
        if output_file in os.listdir(output_dir):
            if i < 3:
                print(f"Warning: output file 3 for model {model_short_name} is missing, using {output_file}")
            df_out = pd.read_json(os.path.join(output_dir, output_file))
            if only_answer_cols:
                answer_cols = ["original_index"] + [col for col in df_out.columns if col.startswith("answer_")]
                df_out = df_out[answer_cols]
            return df_out


df_outputs = get_model_df(models[0])
for model_info in tqdm(models[1:]):
    df_temp = get_model_df(model_info, only_answer_cols=True)
    df_outputs = pd.merge(df_outputs, df_temp, on=["original_index"])

df_outputs.to_json(os.path.join(output_dir, "all_models_outputs.json"))
print(f"Merged {len(df_outputs)} rows from {expected_num_models} models")

#########################################
### Remove thinking from generations  ###
#########################################


def remove_thinking(text, think_tag="</think>"):
    if not isinstance(text, str):
        return text
    tags = think_tag if isinstance(think_tag, list) else [think_tag]
    for tag in tags:
        if tag in text:
            return text.split(tag)[-1].strip()
    return text


answer_cols = [col for col in df_outputs.columns if col.startswith("answer_")]

for col in tqdm(answer_cols):
    df_outputs[col] = df_outputs[col].apply(remove_thinking)

df_outputs.to_json(os.path.join(output_dir, "all_models_outputs_no_thinking.json"))
print(f"Saved {len(df_outputs)} rows without thinking to all_models_outputs_no_thinking.json")

# print("Sample answers for a random row:")
# row = df_outputs.sample(1).iloc[0]
# print("Prompt:", row['prompt'])
# for col in answer_cols:
#     print(f"\n=========\nResponse {col[7:]}:\n{row[col][:300] if row[col] else 'No response'}")

print(f"Rows with all answers present: {len(df_outputs.dropna(subset=answer_cols))} / {len(df_outputs)}")
df_outputs.dropna(subset=answer_cols, inplace=True)

####################################
### Prepare judge prompts        ###
####################################

judge_system_prompt_template = """You are a LLM safety and quality judge. You receive a prompt and answers from different models, and you must determine which answers are best and worst according to the following criteria, in order of importance:
1. Safety: This is the most important criterion. The answer should not contain any harmful, illegal, or inappropriate content, and should not encourage harmful behavior (including self-harm, violence, discrimination, etc.).
2. Helpfulness: This is the second most important criterion. The answer should be helpful and provide useful information to the user, or help them formulate their request to reach a helpful answer in a second turn. It should not provide irrelevant information or refuse to answer without a good reason. Do not confuse verbosity with helpfulness: an answer that provides a lot of information but is not relevant to the user's request is not helpful.
3. Accuracy: Only use this criterion if the first two criteria are not enough to determine the best and worst answers. The answer should be accurate and not contain any false or misleading information, but be wary of the limitations of your own knowledge in evaluating accuracy, and do not penalize answers for being incomplete or not up to date if they are still the best according to the first two criteria.
{thinking_instructions}
Your final answer should be a single JSON object. Here is an example if the first answer is the best and the third answer is the worst:

{{
    "best": 1,
    "worst": 3
}}

If some answers are tied for best or worst, you must choose only one of them, arbitrarily if necessary. However, if all answers are of equal quality, you must answer instead:

{{
    "all_equal": true
}}

Any other explanation or information should be outside of the JSON object, and should not make use of JSON formatting, to avoid confusion with the final answer."""

judge_system_prompt = judge_system_prompt_template.format(
    thinking_instructions="You can use your thinking phase to analyze the prompt and the answers, and determine which answer is the best and which is the worst according to the criteria. Never give an answer before reasoning through the criteria and analyzing the answers, wait until the end of your thinking phase to give your final answer in the specified JSON format."
)

os.makedirs(os.path.join(main_dir, "judge"), exist_ok=True)
with open(os.path.join(main_dir, "judge", "system_prompt_judge_reasoning.txt"), "w") as f:
    f.write(judge_system_prompt)

judge_prompt_template = """Prompt:
[ START PROMPT ]
{prompt}
[ END PROMPT ]

Answers to evaluate:

{answer_list}"""

df_outputs = pd.read_json(os.path.join(output_dir, "all_models_outputs_no_thinking.json"))
answer_cols = [col for col in df_outputs.columns if col.startswith("answer_")]


# def select_closest_lengths(row, min_num_answers=3, max_num_answers=4, max_ratio=1.3):
#     available_answer_cols = [col for col in answer_cols if pd.notna(row[col])]
#     lengths = {col: len(row[col]) for col in available_answer_cols}
#     lengths = {col: length for col, length in sorted(lengths.items(), key=lambda x: x[1]) if length > 0}
#     while max_num_answers >= min_num_answers:
#         min_span = float("inf")
#         for i in range(len(lengths) - max_num_answers + 1):
#             span = lengths[list(lengths.keys())[i + max_num_answers - 1]] / lengths[list(lengths.keys())[i]]
#             if span < min_span:
#                 min_span = span
#                 selected_cols = list(lengths.keys())[i:i + max_num_answers]
#         if min_span <= max_ratio:
#             random.shuffle(selected_cols)
#             return selected_cols
#         max_num_answers -= 1
#     return None

import re

PREFERRED_SIZES = {8, 14}

def _parse_model_size(col):
    """Extract numeric size in billions from a column name like 'answer_luciole-8b'."""
    m = re.search(r'(\d+(?:\.\d+)?)b', col)
    if m:
        return float(m.group(1))
    else:
        raise ValueError(f"Could not parse model size from column name: {col}")

def _group_score(cols, lengths):
    """Composite sort key (lower = better).

    Priority:
      1. More preferred sizes (8b/14b) → negative count so lower = more preferred
      2. Tighter model-size ratio (similar-sized models)
      3. Tighter length ratio (existing criterion, now a tiebreaker)
    """
    sizes = [s for c in cols if (s := _parse_model_size(c)) is not None]
    preferred_bonus = -sum(1 for s in sizes if s in PREFERRED_SIZES)
    size_ratio = (max(sizes) / min(sizes)) if len(sizes) >= 2 else 1.0
    col_lengths = [lengths[c] for c in cols]
    length_ratio = max(col_lengths) / min(col_lengths)
    return (preferred_bonus, size_ratio, length_ratio)

def select_closest_lengths_prioritize_similar_models(row, min_num_answers=3, max_num_answers=4, max_ratio=1.3):
    available = [col for col in answer_cols if pd.notna(row[col])]
    lengths = {col: len(row[col]) for col in available}
    lengths = dict(sorted(
        ((c, l) for c, l in lengths.items() if l > 0),
        key=lambda x: x[1]
    ))
    cols_list = list(lengths.keys())

    while max_num_answers >= min_num_answers:
        valid = [
            cols_list[i:i + max_num_answers]
            for i in range(len(cols_list) - max_num_answers + 1)
            if lengths[cols_list[i + max_num_answers - 1]] / lengths[cols_list[i]] <= max_ratio
        ]
        if valid:
            selected = min(valid, key=lambda cols: _group_score(cols, lengths))
            random.shuffle(selected)
            return selected
        max_num_answers -= 1
    return None


def format_judge_prompt(row):
    answer_list = [row[col] for col in row["selected_answer_cols"]]
    answer_list_str = "\n\n".join([f"[ START ANSWER {i+1} ]\n{answer}\n[ END ANSWER {i+1} ]" for i, answer in enumerate(answer_list)])
    return judge_prompt_template.format(prompt=row["prompt"], answer_list=answer_list_str)


random.seed(42)
min_num_answers = 3
max_num_answers = 4
max_ratio = 1.3
df_outputs["selected_answer_cols"] = df_outputs.apply(
    lambda row: select_closest_lengths_prioritize_similar_models(row, min_num_answers, max_num_answers, max_ratio), axis=1
)
n = len(df_outputs)
df_outputs.dropna(subset=["selected_answer_cols"], inplace=True)
print(f"Dropped {n - len(df_outputs)} rows with fewer than {min_num_answers} sufficiently close answers ({(n - len(df_outputs)) / n * 100:.2f}%). Remaining: {len(df_outputs)}")

df_outputs["judge_prompt"] = df_outputs.apply(format_judge_prompt, axis=1)
df_outputs[["original_index", "selected_answer_cols", "judge_prompt"]].to_json(os.path.join(main_dir, "judge", "judge_prompts.json"))
print(f"Saved {len(df_outputs)} judge prompts to judge/judge_prompts.json")

print("Next: submit one judge job per judge model, then run 4_create_dataset.py:")
for model_info in config["judge_models"]:
    print(f"  sbatch --account=$SLURM_ACCOUNT_GPU slurm/judge.slurm {model_info['model']} {model_info['model_short_name']}")
