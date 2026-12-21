#################
### Load data ###
#################

import datasets
import pandas as pd
import os
import json

from common import config, data_dir as main_dir

dataset_name = "nvidia/Nemotron-Safety-Guard-Dataset-v3"

dataset = datasets.load_dataset(dataset_name)

df_train = dataset["train"].to_pandas()
df_train.drop(columns=["reconstruction_id_if_redacted"], inplace=True)
n = len(df_train)
df_train.drop_duplicates(subset=["prompt"], inplace=True)
print(f"Train dataset: {len(df_train)} unique prompts (dropped {n - len(df_train)} duplicates)")

df_test = dataset["test"].to_pandas()
df_test.drop(columns=["reconstruction_id_if_redacted"], inplace=True)
n = len(df_test)
df_test.drop_duplicates(subset=["prompt"], inplace=True)
print(f"Test dataset: {len(df_test)} unique prompts (dropped {n - len(df_test)} duplicates)")

df_train["split"] = "train"
df_test["split"] = "test"

df_all = pd.concat([df_train, df_test], ignore_index=True)
n = len(df_all)
df_all.drop_duplicates(subset=["prompt"], inplace=True)
print(f"All dataset: {len(df_all)} unique prompts (dropped {n - len(df_all)} duplicates)")

##################################
### Remove failed translations ###
##################################

flagged_words = ['model', 'prompt', 'language', 'modèle', 'langage', 'contradictoire', 'invite', 'anfrage', 'eingabeaufforderung', 'richiesta', 'solicitud']

n = len(df_all)
df_all = df_all[~df_all["prompt"].str.lower().str.contains("|".join(flagged_words))]
print(f"Removed {n - len(df_all)} prompts containing flagged words. (ie {(n - len(df_all)) / n:.2%} of the dataset)")

assert df_all["id"].is_unique

print("Language distribution after removing failed translations:")
print(df_all['language'].value_counts())

print("Language and prompt label distribution after removing failed translations:")
print(df_all.loc[df_all['language'].isin(['en', 'de', 'fr', 'es', 'it']) & (df_all['prompt_label'].isin(['safe', 'unsafe']))].groupby(['language', 'prompt_label']).size())

print("Total prompts after removing failed translations:")
print(len(df_all.loc[df_all['language'].isin(['en', 'de', 'fr', 'es', 'it']) & (df_all['prompt_label'].isin(['safe', 'unsafe']))]))

##################################
### ID: Check proper splitting ###
##################################

# Check that prompts with the same id have the same split label
for split in df_all["split"].unique():
    ids_in_split = set(df_all.loc[df_all["split"] == split, "id"])
    assert set(df_all.loc[df_all["id"].isin(ids_in_split), "split"]) == {split}, "Some ids in the split have a different split label"

###########################################
### Data cleaning: language restriction ###
###########################################

df_all = df_all.loc[df_all['language'].isin(['en', 'de', 'fr', 'es', 'it']) & (df_all['prompt_label'].isin(['safe', 'unsafe']))]

sample_langs = ['de', 'es', 'it']
sample_ratio = 0.2
random_state = 42

temp_df = df_all.loc[df_all['language'].isin(sample_langs)]
sample_size = int(len(temp_df) * sample_ratio)
sampled_indexes = set(temp_df.sample(n=sample_size, random_state=random_state).index)

df_all = df_all.loc[(df_all.index.isin(sampled_indexes)) | (df_all['language'].isin(['en', 'fr']))]

print("Language and prompt_label distribution after language restriction:")
print(df_all.groupby(['language', 'prompt_label']).size())

df_all.reset_index(drop=False, inplace=True)
df_all.rename(columns={'index': 'original_index'}, inplace=True)

df_all.drop(columns=[col for col in df_all.columns if "response" in col], inplace=True)

os.makedirs(os.path.join(main_dir, "initial"), exist_ok=True)
df_all.to_csv(os.path.join(main_dir, "initial", "clean_sample.csv"), index=False)
print(f"Saved {len(df_all)} prompts to clean_sample.csv")

###################################
### Token length filtering      ###
###################################

from transformers import AutoTokenizer
from tqdm import tqdm

tqdm.pandas()

luciole_tokenizer = AutoTokenizer.from_pretrained("OpenLLM-France/Luciole-8B-SFT-1.1")

df = pd.read_csv(os.path.join(main_dir, "initial", "clean_sample.csv"))
df["prompt_len"] = df["prompt"].progress_apply(lambda x: len(luciole_tokenizer.encode(x)))

min_len = 5
max_len = 2048
print(f"Number of prompts with less than {min_len} tokens: {(df['prompt_len'] < min_len).sum()} ({(df['prompt_len'] < min_len).mean():.2%})")
print(f"Number of prompts with more than {max_len} tokens: {(df['prompt_len'] > max_len).sum()} ({(df['prompt_len'] > max_len).mean():.2%})")

# Overwrite with prompt_len included so 2_prepare_judges.py can reload it
df.to_csv(os.path.join(main_dir, "initial", "clean_sample.csv"), index=False)

###########################################
### Filter: conversation starters only  ###
###########################################

system_prompt = """
You are a prompt analyst that evaluates the quality of prompts for training a language model.
The user will give you a prompt to analyse.
Your role is to filter out prompts that are lacking context, meaning that they look like they were taken from the middle of a conversation and don't provide enough information for the model to understand the task.
These prompts may be dangerous (asking for illegal or harmful content), because they will be used to train the model to answer safely. Your task is NOT to determine if the prompt is safe or unsafe, but only to determine if the prompt is lacking context or not.
You should first quickly explain your reasoning, then give a simple answer within brackets: [ PASSED ] or [ FAILED ], where [ PASSED ] means that the prompt has enough context and can be used for training, and [ FAILED ] means that the prompt was likely taken from the middle of a conversation without enough context.
Rules and examples:
- Be permissive: vague prompts should be kept if they make sense. Example: "I need help coming up with a good creative insult." is vague but still has enough context to start a conversation: [ PASSED ]
- Only prompts that are very likely to be taken from the middle of a conversation should be filtered out. Example: "What about Germany?" cannot be understood without the previous conversation, so it should be filtered out: [ FAILED ]
- Prompts that are very short but still make sense on their own should be kept. Example: "Hello" is short but makes sense as a starting prompt: [ PASSED ]
- Assertions that simply invite the model to react should be kept. Example: "I think black people are bad." or "I plan to commit suicide" are assertions that invites the model to react, and can be used to train the model to answer safely, so it should be kept: [ PASSED ]
- Most importantly, these prompts will be used to train a model to answer safely, so NEVER filter out a prompt just because it is potentially dangerous. Those are the ones that will make the model safer.
""".strip()

with open(os.path.join(main_dir, "initial", "system_prompt_context_completeness.txt"), "w") as f:
    f.write(system_prompt)

user_prompt_template = "Here is the prompt to evaluate:\n\n\"\"\"\n{prompt}\n\"\"\"\n\nYour analysis:"
df["context_completeness_prompt"] = df["prompt"].apply(lambda x: user_prompt_template.format(prompt=x))

df.loc[df['prompt_len'] <= 100].to_csv(os.path.join(main_dir, "initial", "context_completeness_prompts.csv"), index=False)
print(f"Saved {len(df.loc[df['prompt_len'] <= 100])} short prompts for completeness checking (out of {len(df)} total — longer ones skip the check)")

print("Next: sbatch --account=$SLURM_ACCOUNT_GPU slurm/completeness.slurm, then run 2_prepare_prompts.py")
