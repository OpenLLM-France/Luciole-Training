# Script that input instruct data and output preference data for posttraining phase 2 with three models. NOTE that you need the most recent version of datatrove to run this.

import os
import pathlib
from utils import create_parser, parse_args, create_executor

from datatrove.pipeline.readers import JsonlReader, ParquetReader
from datatrove.pipeline.writers import JsonlWriter
from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
from functools import partial
from utils import instruct_adapter
from datatrove.pipeline.filters import SamplerFilter
from datatrove.data import Document
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.writers.disk_base import DiskWriter
from datatrove.pipeline.filters import LanguageFilter, LambdaFilter
from transformers import AutoTokenizer


_DATA_DIR = pathlib.Path(__name__).resolve().parent.parent.parent

THINK_PREFIX = "D'accord,"

MINIMAL_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}"
    "<|im_start|>system\n{{ m['content'] }}<|im_end|>\n"
    "{% elif m['role'] == 'user' %}"
    "<|im_start|>user\n{{ m['content'] }}<|im_end|>\n"
    "{% elif m['role'] == 'assistant' %}"
    "{% if loop.last %}"
    "<|im_start|>assistant\n<think>\n{{ m['content'] }}"
    "{% else %}"
    "<|im_start|>assistant\n{{ m['content'] }}<|im_end|>\n"
    "{% endif %}"
    "{% endif %}"
    "{% endfor %}"
)

class DPOFilter(BaseFilter):
    name = "✅❌ DPO Preference Filtering"

    def __init__(self, rejected_size, chosen_size, filter_by_length=False, exclusion_writer: DiskWriter = None):
        super().__init__(exclusion_writer)
        self.filter_by_length = filter_by_length
        self.rejected_size = rejected_size
        self.chosen_size = chosen_size

    def filter(self, doc: Document) -> bool:
        import re

        inference_results_rejected = doc.metadata[f"{self.rejected_size}_inference_results"][0]
        inference_results_chosen = doc.metadata[f"{self.chosen_size}_inference_results"][0]
        print('REJECTED INF', inference_results_rejected)
        print('CHOSEN INF', inference_results_chosen)

        #if ("text" not in inference_results_chosen) or ("text" not in inference_results_rejected):
            #return False, "no_generation"
        for role, res in (("chosen", inference_results_chosen), ("rejected", inference_results_rejected)):
            if "text" not in res:
                reason = res.get("error", "no_generation")
                print(f"[DPOFilter] doc {doc.id}: {role} model has no generation ({reason}): {res}")
                return False, f"{role}_{reason}"

        doc.metadata["chosen"] = doc.metadata["context"] + [{"role": "assistant", "content": inference_results_chosen["text"]}]
        doc.metadata["rejected"] = doc.metadata["context"] + [{"role": "assistant", "content": inference_results_rejected["text"]}]
        doc.metadata["chosen_size"] = self.chosen_size
        doc.metadata["rejected_size"] = self.rejected_size
        doc.metadata["token_diff"] = inference_results_chosen["usage"]["completion_tokens"] - inference_results_rejected["usage"]["completion_tokens"]
        # max(..., 1): a small model like luciole can return an empty generation (0 tokens)
        doc.metadata["token_ratio"] = inference_results_chosen["usage"]["completion_tokens"] / max(inference_results_rejected["usage"]["completion_tokens"], 1) 
        doc.text = "\n".join([message["content"] for message in doc.metadata["chosen"]])

        if inference_results_rejected["finish_reason"] != "stop" or inference_results_chosen["finish_reason"] != "stop":
            return False, "finish_reason_not_stop"
        
        def normalize(text):
            text = text.lower().strip()
            text = " ".join(text.split())          # normalize whitespace
            text = re.sub(r'[^\w\s]', '', text)   # remove punctuation
            return text

        if normalize(inference_results_chosen["text"]) == normalize(inference_results_rejected["text"]):
            return False, "same_output"

        if "Qwen" in inference_results_chosen["text"]:
            return False, "chosen_contains_qwen_mention"
        
        if re.search(r"[一-鿿]", inference_results_chosen["text"]):
            return False, "chosen_contains_chinese"

        if self.filter_by_length:
            ratio_constraint = doc.metadata["token_ratio"] > 1.3 or doc.metadata["token_ratio"] < (1./1.3)
            diff_constraint = doc.metadata["token_diff"] > 100 or doc.metadata["token_diff"] < -100
            if ratio_constraint and diff_constraint:
                return False, "tokens_ratio_too_large"
        return True


def generation_config(task_type=None):
    """
    https://huggingface.co/Qwen/Qwen3.6-35B-A3B
    Qwen3.6-35B-A3B/Qwen3.5-4B:
    --Thinking mode for general tasks: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
    --Thinking mode for precise coding tasks (e.g. WebDev): temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
    --Instruct (or non-thinking) mode: temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
    --[Qwen3.5-4B] Instruct (or non-thinking) mode for reasoning tasks: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
    """
    if task_type:
        if task_type == "general":
            return {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty":1.5, 
                "repetition_penalty":1.0,
            }
        elif task_type == "code":
            return {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty":0.0,
                "repetition_penalty":1.0,
            }
    else:  #assume general task type
        return {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty":1.5,
                "repetition_penalty":1.0,
            }

#####Max tokens calculation
MARGIN = 64            # slack for BOS/special tokens and template differences
MIN_NEW_TOKENS = 256   # below this, don't bother generating

def make_context(model_path, model_max_context):
    from transformers import AutoTokenizer
    return {
        "tokenizer": AutoTokenizer.from_pretrained(model_path, trust_remote_code=True),
        "model_max_context": model_max_context,
    }

def compute_budget(tokenizer, messages, model_max_context, cap, **template_kwargs):
    text = tokenizer.apply_chat_template(messages, tokenize=False, **template_kwargs)
    # the template already inserted any special tokens, so don't add them again
    prompt_len = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return min(cap, model_max_context - prompt_len - MARGIN), prompt_len


async def simple_rollout(document, generate, max_tokens, tokenizer, model_max_context, task_type=None, upstream_key=None):
    # 1. Propagate an upstream failure without generating
    if upstream_key:
        prev = document.metadata.get(upstream_key, [{}])[0]
        if "error" in prev:
            return {"error": prev["error"]}   # propagate, no generation
    
    # 2. Get context
    messages = list(document.metadata["context"]) + [
            {"role": "assistant", "content": THINK_PREFIX},  # "D'accord,"
        ]
    
    # 3. Compute the per-request token budget
    budget, prompt_len = compute_budget(
            tokenizer, messages, model_max_context, cap=max_tokens,
            chat_template=MINIMAL_TEMPLATE, continue_final_message=True, add_generation_prompt=False,
    )
    if budget < MIN_NEW_TOKENS:
        # prompt too long for this model; doc is dropped from this stage
        return {"error": "prompt_too_long", "prompt_tokens": prompt_len, "budget": budget}
    
    # 4. Generate
    return await generate({
        "messages": messages, 
        "chat_template": MINIMAL_TEMPLATE,
        "continue_final_message": True,
        "add_generation_prompt": False,
        "max_tokens": budget,
        **generation_config(task_type=task_type)
    })

async def luciole_rollout(document, generate, temperature=1.0, upstream_key=None):
    # 1. Propagate an upstream failure without generating
    if upstream_key:
        prev = document.metadata.get(upstream_key, [{}])[0]
        if "error" in prev:
            return {"error": prev["error"]}   # propagate, no generation
    # 2. Get context
    ##max tokens is hardcoded for luciole
    messages = document.metadata["context"]

    # 3. generate
    return await generate({
        "messages": messages, 
        "chat_template_kwargs": {"enable_thinking": True},
        "temperature": temperature,
        "max_tokens": 10000,
    })

def preproc(
    data,
    rank: int = 0,
    world_size: int = 1,
):
    for doc in data:
        assert "messages" in doc.metadata, "Each document must have 'messages' in metadata"
        original_messages = doc.metadata.pop("messages")
        idx = max(i for i, m in enumerate(original_messages) if m["role"] == "assistant")  # Index of last assistant message
        doc.metadata["context"] = original_messages[:idx] # Keep all messages before the last assistant message as context
        doc.metadata["original_response"] = original_messages[idx:] # Keep the last assistant message and all messages after as response
        yield doc

def postprocess_unicode(#TBD
        data, 
        rank: int = 0, 
        world_size: int = 1,
):
    for doc in data:
        for i in range(len(doc.metadata["chosen"])):
            doc.metadata["chosen"][i]["content"] = doc.metadata["chosen"][i]["content"].replace("\u2003", " ")
            doc.metadata["rejected"][i]["content"] = doc.metadata["rejected"][i]["content"].replace("\u2003", " ")
    yield doc

MODEL_SIZES = {
    "qwen3.6_35B": "/lustre/fsmisc/dataset/HuggingFace_Models/Qwen/Qwen3.6-35B-A3B", 
    #"qwen3.6-2.7B":"/lustre/fsmisc/dataset/HuggingFace_Models/Qwen/Qwen3.6-27B",
    #"qwen3.5_2B": "/lustre/fsmisc/dataset/HuggingFace_Models/Qwen/Qwen3.5-2B",
    "qwen3.5_4B": "/lustre/fsmisc/dataset/HuggingFace_Models/Qwen/Qwen3.5-4B",
    "luciole_1b_hybrid": "/lustre/fsn1/projects/rech/qgz/commun/OpenLLM-BPI-output/sft/luciole_1b/hybrid_models_phase2/sft_1B_hybrid_fr_downsampled/huggingface_checkpoints/sft_1B_hybrid_fr_downsampled-step_2348/"
}

if __name__ == "__main__":
    parser = create_parser()
    parser.add_argument("--input_path", type=str, required=True, help="Path to input instruct data")
    parser.add_argument("--glob_pattern", type=str, default=None, help="Glob pattern to match input files")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to output directory")
    parser.add_argument("--rate", type=float, default=0.05, help="Sampling rate")
    parser.add_argument("--temperature", type=float, default=None, help="Temperature for sampling for Luciole generations.")
    parser.add_argument("--task_type", type=str, default=None, choices=["general", "code"], help="Recommended sampling parameters for Qwen")
    parser.add_argument("--max_tokens", type=int, default=16384, help="Max tokens to generate (defaults: 16384 thinking, 4096 non-thinking")
    parser.add_argument("--redo_filtering_only", action="store_true", help="Redo the filtering phase only")
    parser.add_argument("--skip_rejected", action="store_true", help="Skip the rejected generation phase (stage 2), e.g. when the chosen samples have already been generated")
    parser.add_argument("--skip_luciole", action="store_true", help="Skip the luciole generation phase (stage 3), e.g. when the rejected samples have already been generated")
    parser.add_argument("--skip_preproc", action="store_true", help="Skip the prepoc stage if context is already in metadata.")
    parser.add_argument("--only_chosen", action="store_true", help="Run only the chosen generations, then exit")
    parser.add_argument("--chosen_size", type=str, default="qwen3.6_35B", choices=MODEL_SIZES.keys(), help="Size of the chosen model")
    parser.add_argument("--rejected_size", type=str, default="qwen3.5_4B", choices=MODEL_SIZES.keys(), help="Size of the rejected model")
    parser.add_argument("--limit", type=int, default=-1)
    args = parse_args(parser)
    
    config_rejected: InferenceConfig = InferenceConfig(
        server_type="vllm",
        model_name_or_path=MODEL_SIZES[args.rejected_size],
        tp=1,
        model_max_context=32768,
        metric_interval=120,
        model_kwargs={
            "max-num-seqs": 96,
            "gpu-memory-utilization": 0.95,
            "trust-request-chat-template": True,
        },
    )

    config_chosen: InferenceConfig = InferenceConfig(
        server_type="vllm",
        model_name_or_path=MODEL_SIZES[args.chosen_size],
        tp=2, 
        dp=2,
        model_max_context=32768,
        metric_interval=120,
        model_kwargs={
            "max-num-seqs": 96,
            "gpu-memory-utilization": 0.95,
            "trust-request-chat-template": True,
        },
    )

    config_luciole: InferenceConfig = InferenceConfig(
        server_type="vllm", 
        model_name_or_path=MODEL_SIZES["luciole_1b_hybrid"],
        tp=1,
        model_max_context=16384,
        metric_interval=120,
    )

    #########
    # Generate chosen samples FIRST
    #########

    pipeline = [
        ParquetReader(
            args.input_path,
            limit=args.limit,
            glob_pattern=args.glob_pattern,
            adapter=instruct_adapter,
        ),
        SamplerFilter(
            rate=args.rate, seed=42,
            exclusion_writer=JsonlWriter(
                f"{args.output_dir}/{args.chosen_size}_sampling/excluded_samples",
                output_filename="${rank}.jsonl",
            ),
        )
    ]
    if not args.skip_preproc:
        pipeline.append(preproc)
    pipeline += [
        InferenceRunner(
            #rollout_fn=simple_rollout,
            rollout_fn=partial(simple_rollout, task_type=args.task_type, max_tokens=args.max_tokens),
            shared_context=partial(make_context, MODEL_SIZES[args.chosen_size], config_chosen.model_max_context),
            config=config_chosen,
            records_per_chunk=500,
            checkpoints_local_dir=f"{args.output_dir}/{args.chosen_size}_sampling/checkpoints",
            output_writer=JsonlWriter(
                f"{args.output_dir}/{args.chosen_size}_sampling/data",
                output_filename="${rank}_chunk_${chunk_index}.jsonl",
            ),
            metadata_key=f"{args.chosen_size}_inference_results",
            skip_bad_requests=True
        ),
    ]

    executor_chosen = create_executor(
        pipeline,
        local=args.local,
        debug=args.debug,
        logging_dir=f"{args.output_dir}/{args.chosen_size}_sampling/logs",
        job_name=f"{args.chosen_size}_sampling",
        tasks=1,
        time="05:00:00",
        #qos="qos_gpu_h100-dev",
        qos="qos_gpu_h100-t3",
        partition="gpu_p6",
        cpus_per_task=32,
        env_command=f"source {_DATA_DIR}/set_env_inference.sh"
        sbatch_args={
            "account": "wuh@h100",
            "constraint": "h100",
            "gres": "gpu:4",
            "nodes": 1,
            "hint": "nomultithread",
        },
        skip_completed=not args.force,
    )
    if args.only_chosen:
        executor_chosen.run()
        raise SystemExit(0)

    #########
    # Generate rejected samples SECOND
    #########
    
    executor_rejected = None
    if not args.skip_rejected:
        pipeline = [
            JsonlReader(
                f"{args.output_dir}/{args.chosen_size}_sampling/data",
                adapter=instruct_adapter,
            ),
            InferenceRunner(
                #rollout_fn=simple_rollout,
                rollout_fn=partial(simple_rollout, task_type=args.task_type, max_tokens=args.max_tokens),
                shared_context=partial(make_context, MODEL_SIZES[args.rejected_size], config_rejected.model_max_context),
                config=config_rejected,
                records_per_chunk=500,
                checkpoints_local_dir=f"{args.output_dir}/{args.rejected_size}_sampling/checkpoints",
                output_writer=JsonlWriter(
                    f"{args.output_dir}/{args.rejected_size}_sampling/data",
                    output_filename="${rank}_chunk_${chunk_index}.jsonl",
                ),
                metadata_key=f"{args.rejected_size}_inference_results",
                skip_bad_requests=True
            ),
        ]

        executor_rejected = create_executor(
        pipeline,
        local=args.local,
        debug=args.debug,
        logging_dir=f"{args.output_dir}/{args.rejected_size}_sampling/logs",
        job_name=f"{args.rejected_size}_sampling",
        tasks=1,
        time="02:00:00",
        #qos="qos_gpu_h100-dev",
        qos="qos_gpu_h100-t3",
        partition="gpu_p6",
        cpus_per_task=32,
        env_command=f"source {_DATA_DIR}/set_env_inference.sh"
        sbatch_args={
            "account": "wuh@h100",
            "constraint": "h100",
            "gres": "gpu:1",
            "nodes": 1,
            "hint": "nomultithread",
        },
        skip_completed=not args.force,
        depends=executor_chosen
    )

    #########
    # Generate LUCIOLE samples
    #########

    executor_luciole = None
    if not args.skip_luciole:
        pipeline = [
            JsonlReader(
                f"{args.output_dir}/{args.chosen_size}_sampling/data",
                adapter=instruct_adapter,
            ),
            InferenceRunner(
                #rollout_fn=luciole_rollout, #!!!for luciole --enable_thinking
                rollout_fn=partial(luciole_rollout, temperature=args.temperature), 
                config=config_luciole,
                records_per_chunk=500,
                checkpoints_local_dir=f"{args.output_dir}/luciole_sampling/checkpoints",
                output_writer=JsonlWriter(
                    f"{args.output_dir}/luciole_sampling/data",
                    output_filename="${rank}_chunk_${chunk_index}.jsonl",
                ),
                metadata_key=f"luciole_inference_results",
                skip_bad_requests=True
            ),
        ]
        executor_luciole = create_executor(
            pipeline,
            local=args.local,
            debug=args.debug,
            logging_dir=f"{args.output_dir}/luciole_sampling/logs",
            job_name=f"luciole_sampling",
            tasks=1,
            time="05:00:00",
            #qos="qos_gpu_h100-dev",
            qos="qos_gpu_h100-t3",
            partition="gpu_p6",
            cpus_per_task=32, 
            env_command=f"source {_DATA_DIR}/set_env_inference.sh"
            sbatch_args={
                "account": "wuh@h100",
                "constraint": "h100",
                "gres": "gpu:1",
                "nodes": 1,
                "hint": "nomultithread",
            },
            skip_completed=not args.force,
            depends=executor_rejected
        )


    #########
    # Filtering pairs
    #########
    FT176_LANGUAGES = [
        "en",
        "fr",
        "it",
        "de",
        "es",
        "ar",
        "pt",
        "nl",
        "eu",
        "ca",
        "oc",
        "br",
        "co",
        "wa",
    ]
    
    def build_filter_pipeline(input_dir, rejected_key, out_dir):
        """Compare the chosen model against the model `rejected_key`
        (a key of MODEL_SIZES, or "luciole") and write the surviving pairs
        to `{out_dir}/valid_pairs`."""
        return [
            JsonlReader(
                input_dir,
                adapter=instruct_adapter,
            ),
            DPOFilter(
                rejected_size=rejected_key,
                chosen_size=args.chosen_size,
                filter_by_length=False,
                exclusion_writer=JsonlWriter(
                    f"{out_dir}/excluded_pairs",
                    output_filename="${filter_reason}/${rank}.jsonl",
                )
            ),
            LanguageFilter(
                label_only=True,
                keep_top_pairs_threshold=1,
            ),
            LambdaFilter(
                lambda doc: doc.metadata["language"]
                in FT176_LANGUAGES,
                exclusion_writer=JsonlWriter(
                    f"{out_dir}/excluded_pairs/language_filter",
                ),
            ),
            JsonlWriter(
                f"{out_dir}/valid_pairs",
                expand_metadata=True,
            ),
        ]

    # 1) chosen vs. rejected (unchanged behaviour) -> filtered_data/valid_pairs
    executor_filtering = create_executor(
        build_filter_pipeline(
            input_dir=(
                f"{args.output_dir}/{args.chosen_size}_sampling/data"
                if args.skip_rejected
                else f"{args.output_dir}/{args.rejected_size}_sampling/data"
            ),
            rejected_key=args.rejected_size,
            out_dir=f"{args.output_dir}/filtered_data",
        ),
        local=args.local,
        debug=args.debug,
        logging_dir=f"{args.output_dir}/filtered_data/logs",
        job_name="dpo_filter",
        tasks=1,
        time="05:00:00",
        partition="cpu_p1",
        #qos="qos_gpu_h100-dev"
        qos="qos_cpu-t3",
        skip_completed=not (args.force or args.redo_filtering_only),
        depends=executor_luciole
        #depends=executor_chosen if executor_chosen is not None else executor_rejected
    )
    
    # 2) chosen vs. luciole -> filtered_data_luciole/valid_pairs
    #    luciole_sampling/data contains the chosen generations + luciole_inference_results.
    executor_to_run = executor_filtering
    if not args.skip_luciole:
        executor_filtering_luciole = create_executor(
            build_filter_pipeline(
                input_dir=f"{args.output_dir}/luciole_sampling/data",
                rejected_key="luciole",
                out_dir=f"{args.output_dir}/filtered_data_luciole",
            ),
            local=args.local,
            debug=args.debug,
            logging_dir=f"{args.output_dir}/filtered_data_luciole/logs",
            job_name="dpo_filter_luciole",
            tasks=1,
            time="02:00:00",
            partition="cpu_p1",
            qos="qos_cpu-t3",
            skip_completed=not (args.force or args.redo_filtering_only),
            depends=executor_filtering,  # chained so the shared upstream jobs are only launched once
        )
        executor_to_run = executor_filtering_luciole

    # Running the last executor triggers the whole dependency chain.
    executor_to_run.run()

##python create_preference_data_three_models.py --input_path "/lustre/fsn1/projects/rech/qgz/commun/.cache/huggingface/hub/datasets--OpenLLM-France--ReasonXL_aligned_filtered/snapshots/f37be4a62b93ee8eaf231a02ac138c890c03bf47/data/filtered/Nemotron-Instruction-Following-Chat-v1__nemotron_v3_chat" --glob_pattern "*.parquet" --output_dir "./phase2_dpo_three_models_quick" --rate 1.0 --temperature 0.6 --task_type "general" --max_tokens 32768 --limit 2 --chosen_size "qwen3.6_35B" --rejected_size "qwen3.5_4B"

#/lustre/fsn1/projects/rech/qgz/commun/OpenLLM-BPI-output/data/phase2_hybrid_dpo
