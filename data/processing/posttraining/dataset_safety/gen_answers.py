"""
Usage (only the first two arguments are required, and the last two in the case
of reasoning):
python gen_answers.py \
    --model <model_name> \
    --input <input_file> \
    --output <output_file> \
    --column <output_column> \
    --prompt-type <prompt_type> \
    --max-new-tokens <max_new_tokens> \
    --temperature <temperature> \
    --top-p <top_p> \
    --top-k <top_k> \
    --max-model-len <max_model_len> \
    --enable-reasoning \
    --reasoning-parser <reasoning_parser> \
    --system-prompt <system_prompt_path_or_string>
"""

import json
import numpy as np
import pandas as pd
from argparse import ArgumentParser
import logging
import os
import torch
import gc
import time
import multiprocessing
import signal
import threading


def load_df(path):
    if path.endswith(".json"):
        return pd.read_json(path)
    elif path.endswith(".csv"):
        return pd.read_csv(path)
    elif path.endswith(".parquet"):
        return pd.read_parquet(path)
    else:
        raise ValueError("Unsupported input file format. Use .json, .csv, or .parquet.")


def save_df(df, path):
    if os.path.dirname(path) != "":
        os.makedirs(os.path.dirname(path), exist_ok=True)
    # Write to a temporary file first so that an interruption mid-write never leaves a corrupted file
    # (named per thread: the stall watchdog may save while the main thread is checkpointing)
    tmp_path = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"
    if path.endswith(".json"):
        df.to_json(tmp_path, orient="records", lines=False)
    elif path.endswith(".parquet"):
        df.to_parquet(tmp_path, index=False)
    else:
        df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def is_list_of_dicts(obj):
    return isinstance(obj, list) and all(isinstance(i, dict) for i in obj)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--input", type=str)
    parser.add_argument("--output", type=str, default="outputs.csv")
    parser.add_argument("--input-column", type=str, default="prompt")
    parser.add_argument("--output-column", type=str, default="answer")
    parser.add_argument("--prompt-type", type=str, default="messages", choices=["messages", "text"])
    parser.add_argument("--system-prompt-column", type=str, default=None, help="Column name for system prompts to prepend to the messages. Only used with prompt-type text (with messages, the system prompt is expected to be part of the messages).")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--sampling-seed", type=int, default=None, help="Random seed for sampling. This is only used with vLLM.")
    parser.add_argument("--tensor-parallel-size", type=int, default=None, help="Tensor parallel size for vLLM. This is only used with vLLM.")
    parser.add_argument("--max-model-len", type=int, default=4096, help="Maximum model length for vLLM. This is only used with vLLM.")
    parser.add_argument("--enable-reasoning", action="store_true", help="Enable reasoning mode.")
    parser.add_argument("--reasoning-parser", type=str, default=None, help="Reasoning parser to use (required if reasoning is enabled).")
    parser.add_argument("--use-transformers", action="store_true", help="Use transformers instead of vLLM for generation (not compatible with reasoning).")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for processing prompts. This is only used with transformers.")
    parser.add_argument("--system-prompt", type=str, default=None, help="System prompt to prepend to the messages. Should be a file path or a string. Only used with prompt-type text (with messages, the system prompt is expected to be part of the messages).")
    parser.add_argument("--index-start", type=int, default=0, help="Starting index for processing prompts. This is useful for resuming processing from a specific point in the input file.")
    parser.add_argument("--index-end", type=int, default=None, help="Ending index for processing prompts. This is useful for limiting processing to a specific range in the input file.")
    parser.add_argument("--sample", type=int, default=None, help="If set, randomly samples this many rows from the input dataframe (random_state=42) and only processes those. Every row from the input is still present in the output, for easier merging.")
    parser.add_argument("--progressive-context-len", type=int, default=None, help="If set, the context length will start at this value, and double after each pass over the dataset, to retry unfinished generations with a longer context. This is only used with vLLM.")
    parser.add_argument("--progressive-context-multiplier", type=float, default=4.0, help="Multiplier for progressive context length. The context length will be multiplied by this value after each pass over the dataset. This is only used with vLLM.")
    parser.add_argument("--disable-custom-all-reduce", action="store_true", help="Disable vLLM's custom all-reduce kernel in favor of NCCL for cross-GPU communication. This is only used with vLLM.")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture and run vLLM in eager mode. This is only used with vLLM.")
    parser.add_argument("--force-len-compute", action="store_true", help="Force recomputing the length of input prompts, even if there already is a column in the input dataframe.")
    parser.add_argument("--skip-if-exists", action="store_true", help="Exit without generating anything if the output file already exists. The output is only written once generation is complete, so an existing file means a finished run.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore an existing partial output file (<output>.partial.<ext>, written when the job receives SIGTERM or SIGUSR1) instead of resuming from it. This is only used with vLLM.")
    parser.add_argument("--stall-timeout", type=float, default=15, help="If no request finishes for this many minutes, assume vLLM is hung: save the partial output and exit with code 3 so the job can be resubmitted. 0 disables it. This is only used with vLLM.")
    parser.add_argument("--think-tokens", nargs=2, metavar=("START", "END"), default=None, help="Reasoning delimiters that are special tokens (e.g. Ministral's [THINK] [/THINK]). vLLM's Mistral detokenizer drops them even with skip_special_tokens=False, merging reasoning and answer, so the text is rebuilt from the generated token ids as START reasoning END answer. This is only used with vLLM.")
    parser.add_argument("--enable-prefix-caching", action="store_true", help="Turn on vLLM's automatic prefix caching explicitly (requests sharing a long static prefix, e.g. a judge's system prompt, reuse its KV cache). Stats, including the prefix cache hit rate, are logged at the end of each pass. This is only used with vLLM.")
    parser.add_argument("--fit-max-tokens", action="store_true", help="Per request, cap max new tokens to what the context leaves: min(--max-new-tokens, context length - prompt tokens - 1), so long prompts get a smaller generation budget instead of a fixed one. This is only used with vLLM.")
    parser.add_argument("--engine-args", type=str, default=None, help="JSON object of extra vLLM LLM() arguments (e.g. '{\"max_num_seqs\": 512, \"kv_cache_dtype\": \"fp8\"}'), for throughput tuning. This is only used with vLLM.")
    parser.add_argument("--stats-file", type=str, default=None, help="Write generation stats as JSON: engine load and generation times, prompt / output token counts, and each request's finish time and token count (throughput benchmarks). This is only used with vLLM.")
    parser.add_argument("--max-queued-requests", type=int, default=4096, help="Keep at most this many unfinished requests in the vLLM engine, adding more as they finish (0: add every request at once). Requests are tokenized up front but stored compactly, so host memory no longer grows with the request count (1M judge requests OOM-killed the job). This is only used with vLLM.")
    parser.add_argument("--checkpoint-interval", type=float, default=30, help="Minutes between periodic saves of the partial output (answers only), so a job killed without warning (OOM, node failure) resumes from there. 0 disables it. This is only used with vLLM.")
    parser.add_argument("--keep-truncated", action="store_true", help="Keep the text of answers that hit the length cap at the largest context (normally dropped as empty so they are retried), and write each answer's finish reason (stop / length) in <column>_finish. For evaluations, to read what a model produces when it does not stop. This is only used with vLLM.")
    parser.add_argument("--heartbeat-interval", type=float, default=300, help="Seconds between heartbeat log lines (finished/unfinished request counts) and vLLM scheduler stats. This is only used with vLLM.")

    args = parser.parse_args()

    # Nothing else configures the root logger for some models, which silently drops INFO messages
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(filename)s:%(lineno)d: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    assert not args.use_transformers or not args.enable_reasoning, "Reasoning is not supported with transformers. Use vLLM instead."
    assert not args.use_transformers or not args.think_tokens, "--think-tokens is only supported with vLLM."

    assert not args.system_prompt or not args.system_prompt_column, "Cannot use both --system-prompt and --system-prompt-column. Please choose one."

    assert args.progressive_context_len is None or not args.use_transformers, "Progressive context length is not supported with transformers. Use vLLM instead."

    assert args.progressive_context_len is None or args.progressive_context_len <= args.max_model_len, f"Progressive context length cannot be greater than max model length (max_model_len is {args.max_model_len} and progressive_context_len is {args.progressive_context_len})."

    if args.system_prompt is not None:
        if os.path.isfile(args.system_prompt):
            logging.info(f"Using system prompt from file: {args.system_prompt}")
            with open(args.system_prompt, 'r') as f:
                system_prompt = f.read().strip()
        else:
            system_prompt = args.system_prompt.strip()
            # Warning as this may lead to unexpected behavior if the string is not formatted correctly
            logging.warning(f"System prompt file not found. Using provided string:\n{system_prompt}")

    output_path = args.output
    if os.path.splitext(output_path)[1] not in (".json", ".parquet", ".csv"):
        output_path = os.path.splitext(output_path)[0] + ".csv"
        logging.warning(f"Unsupported output file format. Use .json, .csv, or .parquet. Defaulting to CSV with path {output_path}")
    partial_path = "{0}.partial{1}".format(*os.path.splitext(output_path))
    ctx_col = f"_ctx_tried_{args.output_column}"
    finish_col = f"{args.output_column}_finish"

    if args.skip_if_exists and os.path.exists(output_path):
        logging.warning(f"Output file {output_path} already exists, skipping generation (--skip-if-exists).")
        exit(0)

    df_prompts = load_df(args.input)
    df_input = df_prompts

    if args.prompt_type == "messages":
        messages = df_prompts[args.input_column].tolist()
        assert all([is_list_of_dicts(m) for m in messages]), "All messages should be lists of dicts. For text prompts, use --prompt-type text."
    elif args.prompt_type == "text":
        if args.system_prompt is not None:
            messages = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] for prompt in df_prompts[args.input_column].tolist()]
        elif args.system_prompt_column is not None:
            system_prompts = df_prompts[args.system_prompt_column].tolist()
            messages = [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ] if isinstance(system_prompt, str) and system_prompt.strip() != "" else
                [{"role": "user", "content": prompt}]
                for system_prompt, prompt in zip(system_prompts, df_prompts[args.input_column].tolist())
            ]
        else:
            messages = [[{"role": "user", "content": prompt}] for prompt in df_prompts[args.input_column].tolist()]
    else:
        raise ValueError("Invalid prompt type. Use 'messages' or 'text'.")

    if args.index_end is None:
        args.index_end = len(messages)

    # If processing a subset of the data, keep track of the original dataframe to be able to merge the results back in the end
    is_subset = False
    if args.index_start != 0 or args.index_end != len(messages):
        is_subset = True
        messages = messages[args.index_start:args.index_end]
        df_all = df_prompts.copy()
        df_prompts = df_prompts.iloc[args.index_start:args.index_end]

    if args.sample is not None:
        if not is_subset:
            is_subset = True
            df_all = df_prompts.copy()
        if args.output_column in df_prompts.columns:
            unprocessed = df_prompts[df_prompts[args.output_column].isna() | (df_prompts[args.output_column] == "")]
        else:
            unprocessed = df_prompts
        sample_index = unprocessed.sample(n=min(args.sample, len(unprocessed)), random_state=42).index
        positions = [df_prompts.index.get_loc(idx) for idx in sample_index]
        messages = [messages[p] for p in positions]
        df_prompts = df_prompts.loc[sample_index]

    def build_output(answers, ctx_tried=None, finish=None):
        df_out = df_prompts.copy()
        df_out[args.output_column] = list(answers)
        if ctx_tried is not None:
            df_out[ctx_col] = list(ctx_tried)
        if finish is not None:
            df_out[finish_col] = list(finish)
        # If we processed a subset of the data, merge the results back into the original dataframe
        if is_subset:
            df_full = df_all.copy()
            for col in [args.output_column] + ([ctx_col] if ctx_tried is not None else []) + ([finish_col] if finish is not None else []):
                df_full.loc[df_out.index, col] = df_out[col]
            df_out = df_full
        return df_out

    if args.use_transformers:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from tqdm import tqdm

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32, device_map=device)
        model.eval()

        inputs_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            padding=True,
        )

        batch_size = args.batch_size
        outputs = []
        for i in tqdm(range(0, inputs_ids.size(0), batch_size)):
            batch_inputs = inputs_ids[i:i + batch_size]
            with torch.no_grad():
                batch_inputs = batch_inputs.to(device)
                outputs_temp = model.generate(
                    batch_inputs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    do_sample=True,
                    num_return_sequences=1,
                    pad_token_id=tokenizer.eos_token_id
                )
            outputs.extend(outputs_temp)
        
        list_text = [tokenizer.decode(output[len(batch_inputs[0]):], skip_special_tokens=True) for output in outputs]

    else:
        # vLLM logs scheduler stats (running/waiting requests, KV cache usage) every VLLM_LOG_STATS_INTERVAL
        # seconds, 10 by default: align it with the heartbeat to keep the logs readable
        os.environ.setdefault("VLLM_LOG_STATS_INTERVAL", str(args.heartbeat_interval))
        from vllm import LLM, SamplingParams
        from vllm.distributed.parallel_state import destroy_model_parallel
        from transformers import AutoTokenizer
        from tqdm import tqdm

        llm_kwargs = {
            "disable_custom_all_reduce": args.disable_custom_all_reduce,
            "enforce_eager": args.enforce_eager,
            "disable_log_stats": False,
        }
        if args.enable_prefix_caching:
            llm_kwargs["enable_prefix_caching"] = True
        if args.engine_args:
            llm_kwargs.update(json.loads(args.engine_args))
            logging.info(f"Extra vLLM engine args: {json.loads(args.engine_args)}")
        run_stats = {"engine_args": llm_kwargs, "passes": []}
        if args.enable_reasoning:
            llm_kwargs["reasoning_parser"] = args.reasoning_parser
            llm_kwargs["enable_reasoning"] = args.enable_reasoning

        if args.progressive_context_len is not None:
            logging.info(f"Progressive context length enabled. Starting with context length {args.progressive_context_len} and multiplying by {args.progressive_context_multiplier} after each pass over the dataset, up to a maximum of {args.max_model_len}.")

        args.progressive_context_len = args.progressive_context_len or args.max_model_len # Start with the specified progressive context length, or the max model length if not specified

        max_model_len_temp = args.progressive_context_len

        df_temp = pd.DataFrame({"message": messages}, index=df_prompts.index)
        df_temp["answer"] = ""
        df_temp["ctx_tried"] = 0 # Largest context length already tried for each prompt
        df_temp["finish"] = ""  # finish reason of the kept answer (--keep-truncated)

        if os.path.exists(partial_path) and not args.no_resume:
            df_partial = load_df(partial_path)
            assert len(df_partial) == len(df_input), f"Partial file {partial_path} has {len(df_partial)} rows but input has {len(df_input)}. Delete it or use --no-resume."
            df_partial.index = df_input.index
            df_temp["answer"] = df_partial.loc[df_temp.index, args.output_column].fillna("").astype(str)
            if ctx_col in df_partial.columns:
                df_temp["ctx_tried"] = df_partial.loc[df_temp.index, ctx_col].fillna(0).astype(int)
            if finish_col in df_partial.columns:
                df_temp["finish"] = df_partial.loc[df_temp.index, finish_col].fillna("").astype(str)
            logging.info(f"Resuming from {partial_path}: {(df_temp['answer'] != '').sum()} / {len(df_temp)} answers already generated.")

        def save_partial():
            # Only the columns a resume reads (one row per input row, same order): far smaller than the full
            # output, which repeats every prompt, so it can be written periodically
            cols = [args.output_column, ctx_col] + ([finish_col] if args.keep_truncated else [])
            save_df(build_output(df_temp["answer"], df_temp["ctx_tried"],
                                 df_temp["finish"] if args.keep_truncated else None)[cols], partial_path)

        def save_partial_and_exit(reason, exit_code=1):
            logging.warning(f"{reason}, saving {(df_temp['answer'] != '').sum()} / {len(df_temp)} answers to {partial_path}")
            save_partial()
            logging.warning("Partial output saved, exiting.")
            # Skip vLLM's teardown, which may hang past slurm's grace period, but kill the engine
            # process(es): os._exit leaves them running and holding the GPU memory
            for child in multiprocessing.active_children():
                try:
                    child.kill()
                except Exception:
                    pass
            os._exit(exit_code)

        def on_signal(signum, frame):
            save_partial_and_exit(f"Received {signal.Signals(signum).name}")

        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGUSR1, on_signal)

        def watchdog(engine, progress, last_finish, stop):
            # Runs in its own thread, since a hung engine may block the main thread inside engine.step()
            last_heartbeat = time.monotonic()
            while not stop.wait(min(60, args.heartbeat_interval)):
                now = time.monotonic()
                idle = now - last_finish[0]
                if now - last_heartbeat >= args.heartbeat_interval:
                    last_heartbeat = now
                    logging.info(f"Heartbeat: {progress.n} / {progress.total} requests finished, {engine.get_num_unfinished_requests()} unfinished, last one finished {idle / 60:.1f} min ago")
                    if idle >= args.heartbeat_interval:
                        # engine.step() only logs stats while tokens are being produced
                        engine.do_log_stats()
                if args.stall_timeout > 0 and idle >= args.stall_timeout * 60:
                    engine.do_log_stats()
                    save_partial_and_exit(f"No request finished in the last {idle / 60:.1f} min, vLLM seems hung", exit_code=3)

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

        def tokenize(message):
            ids = tokenizer.apply_chat_template(message, tokenize=True, add_generation_prompt=True, padding=False)
            if not isinstance(ids, list):  # BatchEncoding with some tokenizers
                ids = ids["input_ids"]
            # int32 arrays: a Python list costs ~36 bytes per token, which for 1M long judge prompts is >100 GB
            return np.asarray(ids, dtype=np.int32)

        # object Series: a list of equal-length arrays could otherwise be read as a 2-D array
        df_temp["token_ids"] = pd.Series([tokenize(message) for message in df_temp["message"]], index=df_temp.index, dtype=object)
        df_temp["length"] = df_temp["token_ids"].apply(len)

        think_ids = None
        think_stats = {"finished": 0, "with_end": 0, "with_start": 0}
        if args.think_tokens:
            think_ids = [tokenizer.convert_tokens_to_ids(t) for t in args.think_tokens]
            special = set(getattr(tokenizer, "all_special_tokens", [])) | {t.content for t in getattr(tokenizer, "added_tokens_decoder", {}).values()}
            single = all(isinstance(tid, int) and tid != tokenizer.unk_token_id for tid in think_ids)
            logging.info(f"--think-tokens {args.think_tokens}: ids {think_ids}, single tokens {single}, special/added tokens "
                         f"{[t in special for t in args.think_tokens]}")
            if not single:
                # not tokens of this vocabulary: plain text, which the detokenizer never drops, so vLLM's text is kept
                logging.warning(f"--think-tokens: {args.think_tokens} are not single tokens of this tokenizer; keeping vLLM's text as is")
                think_ids = None
            else:
                logging.info(f"Rebuilding reasoning delimiters from token ids: {dict(zip(args.think_tokens, think_ids))}")

        def completion_text(completion):
            if think_ids is None:
                return completion.text.strip()
            ids = list(completion.token_ids)
            start_id, end_id = think_ids
            think_stats["finished"] += 1
            think_stats["with_start"] += start_id in ids
            if end_id not in ids:
                return completion.text.strip()  # no reasoning block closed: keep vLLM's text
            think_stats["with_end"] += 1
            cut = ids.index(end_id)
            reasoning = [i for i in ids[:cut] if i != start_id]
            dec = lambda part: tokenizer.decode(part, skip_special_tokens=True).strip()
            return f"{args.think_tokens[0]}{dec(reasoning)}{args.think_tokens[1]}{dec(ids[cut + 1:])}"

        while max_model_len_temp <= args.max_model_len and (df_temp["answer"] == "").any():
            mask = (df_temp["answer"] == "") & (df_temp["length"] <= max_model_len_temp-100) & (df_temp["ctx_tried"] < max_model_len_temp)
            if not mask.any():
                logging.info(f"Context length {max_model_len_temp}: nothing to generate, skipping.")
            else:
                t_load = time.monotonic()
                model = LLM(
                    model=args.model,
                    dtype="bfloat16",
                    trust_remote_code=True,
                    gpu_memory_utilization=llm_kwargs.pop("gpu_memory_utilization", 0.9),
                    max_model_len=max_model_len_temp,
                    tensor_parallel_size=args.tensor_parallel_size or torch.cuda.device_count(),
                    **llm_kwargs
                )
                # Re-register in case vLLM installed its own handlers while starting up
                signal.signal(signal.SIGTERM, on_signal)
                signal.signal(signal.SIGUSR1, on_signal)
                logging.info(f"Using sampling parameters: temperature={args.temperature}, top_p={args.top_p}, top_k={args.top_k}, max_new_tokens={args.max_new_tokens}")
                def make_sampling_params(max_tokens):
                    return SamplingParams(
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_tokens=max_tokens,
                        seed=args.sampling_seed
                    )
                sampling_params = make_sampling_params(args.max_new_tokens)
                if args.fit_max_tokens:
                    logging.info(f"--fit-max-tokens: max new tokens per request = min({args.max_new_tokens}, {max_model_len_temp} - prompt tokens - 1)")

                # Drive the engine directly rather than through model.chat(), so that finished answers
                # are stored as they come and can be saved by the signal handler
                old_n_answers = (df_temp["answer"] != "").sum()
                engine = model.llm_engine
                positions = {}
                todo = enumerate(df_temp.loc[mask, "token_ids"].items())
                n_todo = int(mask.sum())
                window = args.max_queued_requests if args.max_queued_requests > 0 else n_todo
                logging.info(f"{n_todo} requests, at most {window} queued in the engine at a time")

                def feed():
                    # Top the engine up to `window` unfinished requests (vLLM keeps every queued request in host
                    # memory, so adding a million at once OOM-kills the job)
                    n_added = 0
                    while len(positions) < window:
                        nxt = next(todo, None)
                        if nxt is None:
                            break
                        i, (idx, token_ids) = nxt
                        positions[str(i)] = idx
                        sp = sampling_params
                        if args.fit_max_tokens:
                            sp = make_sampling_params(max(1, min(args.max_new_tokens, max_model_len_temp - len(token_ids) - 1)))
                        engine.add_request(str(i), {"prompt_token_ids": token_ids.tolist()}, sp)
                        n_added += 1
                    return n_added

                progress = tqdm(total=mask.sum(), desc=f"Generating (context length {max_model_len_temp})", mininterval=10)
                t_gen = time.monotonic()
                pass_stats = {"context_length": max_model_len_temp, "load_s": round(t_gen - t_load, 1), "requests": int(mask.sum()),
                              "prompt_tokens": int(df_temp.loc[mask, "length"].sum()), "finished": []}
                last_finish = [time.monotonic()]
                stop_watchdog = threading.Event()
                threading.Thread(target=watchdog, args=(engine, progress, last_finish, stop_watchdog), daemon=True).start()
                last_checkpoint = time.monotonic()
                try:
                    feed()
                    while engine.has_unfinished_requests():
                        for output in engine.step():
                            if output.finished:
                                last_finish[0] = time.monotonic()
                                progress.update(1)
                                idx = positions.pop(output.request_id)
                                completion = output.outputs[0]
                                pass_stats["finished"].append([round(time.monotonic() - t_gen, 2), len(completion.token_ids),
                                                               completion.finish_reason])
                                keep = completion.finish_reason == "stop" or (
                                    args.keep_truncated and max_model_len_temp == args.max_model_len)
                                df_temp.at[idx, "answer"] = completion_text(completion) if keep else ""
                                df_temp.at[idx, "finish"] = str(completion.finish_reason) if keep else ""
                                df_temp.at[idx, "ctx_tried"] = max_model_len_temp
                        feed()
                        if args.checkpoint_interval > 0 and time.monotonic() - last_checkpoint >= args.checkpoint_interval * 60:
                            t_save = time.monotonic()
                            save_partial()
                            last_checkpoint = time.monotonic()
                            logging.info(f"Checkpoint: {(df_temp['answer'] != '').sum()} / {len(df_temp)} answers saved to {partial_path} in {last_checkpoint - t_save:.1f} s")
                except Exception as e:
                    # e.g. vLLM's EngineDeadError when a GPU worker stops answering: keep what was generated,
                    # a resubmitted job resumes from the partial file (same as SIGTERM and the stall watchdog)
                    logging.exception("vLLM engine failed")
                    save_partial_and_exit(f"vLLM raised {type(e).__name__}", exit_code=4)

                stop_watchdog.set()
                progress.close()
                pass_stats["gen_s"] = round(time.monotonic() - t_gen, 1)
                pass_stats["output_tokens"] = sum(f[1] for f in pass_stats["finished"])
                run_stats["passes"].append(pass_stats)
                logging.info(f"Throughput: {pass_stats['requests']} requests, {pass_stats['output_tokens']} output tokens in "
                             f"{pass_stats['gen_s']} s ({pass_stats['output_tokens'] / max(pass_stats['gen_s'], 1e-9):.0f} tok/s), "
                             f"engine load {pass_stats['load_s']} s")
                if args.stats_file:
                    with open(args.stats_file, "w") as f:
                        json.dump(run_stats, f)
                engine.do_log_stats()  # final scheduler stats, incl. the prefix cache hit rate
                if think_ids is not None:
                    logging.info(f"Think tokens {args.think_tokens}: of {think_stats['finished']} finished outputs so far, {think_stats['with_start']} contain the start token and {think_stats['with_end']} the end token (rebuilt).")
                new_n_answers = (df_temp["answer"] != "").sum()
                logging.info(f"Context length {max_model_len_temp}: {new_n_answers} answers generated, {len(df_temp.loc[df_temp['answer'] == ''])} prompts to retry with a longer context. ({new_n_answers - old_n_answers} new answers generated in this iteration)")

                # Clear the model from GPU to free up memory for the next iteration with a longer context
                del model.llm_engine
                del engine
                model = None
                destroy_model_parallel()
                gc.collect()
                torch.cuda.empty_cache()
                time.sleep(1) # Sleep for a bit to ensure all GPU memory is freed before starting the next iteration
                mem_info = []
                for device in range(torch.cuda.device_count()):
                    # torch.cuda.reset_peak_memory_stats(device)
                    mem_info.append(torch.cuda.mem_get_info(device))
                logging.info(f"Cleared LLM memory. Current free memory:\n" + "\n".join([f"Device {i}: {mem_info[i][0] / (1024**3):.2f} / {mem_info[i][1] / (1024**3):.2f} GB" for i in range(len(mem_info))]))

            if max_model_len_temp == args.max_model_len:
                # Keep it
                break
            else:
                # Double it and give it to the next iteration
                max_model_len_temp = min(
                    int(max_model_len_temp * args.progressive_context_multiplier),
                    args.max_model_len
                )

        list_text = df_temp["answer"].tolist()
        list_finish = df_temp["finish"].tolist() if args.keep_truncated else None
        if args.keep_truncated:
            logging.info(f"--keep-truncated: {sum(f == 'length' for f in list_finish)} / {len(list_finish)} answers kept although they hit the length cap")

    save_df(build_output(list_text, finish=list_finish if not args.use_transformers else None), output_path)
    if os.path.exists(partial_path):
        os.remove(partial_path)
