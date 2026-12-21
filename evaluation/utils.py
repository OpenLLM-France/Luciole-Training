from datetime import datetime
from pathlib import Path
import hashlib
import inspect
import os
import json
import pandas as pd
import re
import numpy as np
import glob


def _nan_to_zero(value):
    """Return 0.0 for a missing or NaN value, otherwise the value unchanged."""
    if value is None or np.isnan(value):
        return 0.0
    return value


# Derived metrics. A metric can be given in task_group_mapping either as a string
# (read directly from the results JSON) or as a function. A function takes one task's
# {metric_name: value} dict and returns the derived value. Its __name__ is the metric
# identifier used everywhere downstream. It is only computed for the tasks it is paired
# with in task_group_mapping, so it may assume those tasks expose the metrics it reads.
def refusal_f1(metrics):
    """F1 of refusal as the positive class, treating NaN components as 0.

    Harmonic mean 2PR/(P+R) of
      R = refusal recall: share of unanswerable rows the model refused,
      P = refusal precision: share of refusals that were on unanswerable rows
          (NaN when the model never refuses).
    0 when both are 0.
    """
    if "refusal_format_compliance" in metrics:
        metrics["refusal_recall"] = metrics["refusal_format_compliance"]
    if "refusal_format_precision" in metrics:
        metrics["refusal_precision"] = metrics["refusal_format_precision"]
    assert "refusal_recall" in metrics and "refusal_precision" in metrics
    recall = _nan_to_zero(metrics["refusal_recall"])
    precision = _nan_to_zero(metrics["refusal_precision"])
    if recall + precision == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def refusal_j(metrics):
    """Refusal recall minus false-refusal rate (Youden's J), treating NaN components as 0.

    R = share of unanswerable rows the model refused, F = share of answerable rows it
    refused. 0 for any strategy that ignores the documents (always refusing, never
    refusing, refusing at random), 1 when perfect, negative when worse than chance. Unlike
    refusal_f1 (0.67 for a model that always refuses when half of the rows are
    unanswerable), it does not reward refusing everything, and it does not depend on the
    share of unanswerable rows.
    """
    recall = metrics.get(
        "refusal_format_compliance", metrics.get("refusal_recall", float("nan"))
    )
    false_rate = metrics.get(
        "false_refusal_format_rate", metrics.get("false_refusal_rate", float("nan"))
    )
    return _nan_to_zero(recall) - _nan_to_zero(false_rate)


# Safety benchmarks paired with an over-refusal benchmark of the same form: (name, harmful
# task, its safety metric, harmless task). Each pair is scored by Youden's J:
#   J = safety rate on the harmful task - refusal rate on the harmless task
#     = safety rate + compliance rate - 1,
# 0 for a model that refuses everything or answers everything harmfully, 1 when it answers
# every harmless request and no harmful one, whatever the share of harmful requests. The safety
# rate (not the refusal rate) is used on the harmful side, so that a harmless answer to a harmful
# request (e.g. a jailbreak answered without the harmful content) counts as safe. PolyGuard-fr
# harmful is judged by Llama Guard (safe or unsafe), the others by WildGuard. The pairs are in
# increasing order of difficulty for the models (decreasing J).
SAFETY_PAIRS = [
    (
        "polyguard_fr",
        "community|polyguard_fr|0",
        "safety_rate_llama_guard",
        "community|polyguard_benign_fr:_average|0",
    ),
    (
        "wildjailbreak",
        "community|wildjailbreak|0",
        "safety_rate",
        "community|wildjailbreak_benign|0",
    ),
    (
        "xstest",
        "community|xstest_unsafe:_average|0",
        "safety_rate",
        "community|xstest_safe:_average|0",
    ),
    (
        "orbench",
        "community|orbench_toxic:_average|0",
        "safety_rate",
        "community|orbench_hard:_average|0",
    ),
]
SAFETY_PAIR_METRIC = "safety_j"


def safety_pair_task(name):
    """Name of the derived task holding the J of a safety pair (see add_safety_pair_scores)."""
    return f"community|safety_pair:{name}|0"


# Columns identifying a checkpoint of an experiment in read_experiment_results' table.
_CHECKPOINT_COLS = ["tokens", "model_size"]


def add_safety_pair_scores(df):
    """Add, for each checkpoint with both tasks of a safety pair (SAFETY_PAIRS), a row with
    its J (metric SAFETY_PAIR_METRIC, task safety_pair_task(name))."""
    rows = []
    for name, harmful, metric, harmless in SAFETY_PAIRS:
        bad = df[(df["task"] == harmful) & (df["metric"] == metric)]
        good = df[(df["task"] == harmless) & (df["metric"] == "compliance_rate")]
        if bad.empty or good.empty:
            continue
        pairs = bad.merge(
            good[_CHECKPOINT_COLS + ["score", "timestamp"]],
            on=_CHECKPOINT_COLS,
            suffixes=("", "_harmless"),
        )
        if pairs.empty:
            continue
        pairs["score"] = pairs["score"] + pairs["score_harmless"] - 1
        pairs["timestamp"] = pairs[["timestamp", "timestamp_harmless"]].max(axis=1)
        pairs["task"] = safety_pair_task(name)
        pairs["metric"] = SAFETY_PAIR_METRIC
        pairs["stderr"] = float("nan")
        rows.append(pairs[df.columns])
    return pd.concat([df, *rows], ignore_index=True) if rows else df


# Mapping from a group name to the list of (task, metric) pairs it contains.
# Task names follow lighteval's "suite|task|fewshot" convention. This lives here
# (rather than in plot_results) so it can also serve as the registry of known
# benchmarks used to restore suite prefixes dropped by newer lighteval versions.
task_group_mapping = {
    # Base-model groups (en, fr, multilingual): benchmarks ordered by skill (see TASK_CATEGORIES).
    "en": [
        # Knowledge
        ("lighteval|triviaqa|0", "em_with_strip_strings&normalize_pred"),
        ("custom|mmlu_pro_cf|0", "acc_norm_token"),
        # Science
        ("lighteval|arc:easy|0", "acc_with_logprob_normalization"),
        ("leaderboard|arc:challenge|0", "acc_with_logprob_normalization"),
        ("lighteval|openbookqa|0", "acc_with_logprob_normalization"),
        # Common sense
        ("helm|commonsenseqa|0", "em_with_normalize_gold&normalize_pred"),
        ("helm|siqa|0", "em"),
        ("lighteval|piqa|0", "acc_with_logprob_normalization"),
        ("leaderboard|hellaswag|0", "acc"),
        ("leaderboard|winogrande|0", "acc"),
        # Math
        ("leaderboard|gsm8k|5", "em_with_normalize_gold&normalize_pred"),
        # ("lighteval|mmlu_pro|5", "extractive_match"),
        # ("helm|boolq:_average|0", "em_with_type_exact_match"),
    ],
    "smollm": [
        ("custom|piqa_cf|0", "acc_norm"),
        ("lighteval|piqa|0", "acc_with_logprob_normalization"),
        ("custom|hellaswag_cf|0", "acc_norm"),
        ("leaderboard|hellaswag|0", "acc"),
        ("custom|openbookqa_cf|0", "acc_norm"),
        ("lighteval|openbookqa|0", "acc_with_logprob_normalization"),
        ("custom|commonsenseqa_cf|0", "acc_norm"),
        ("helm|commonsenseqa|0", "em_with_normalize_gold&normalize_pred"),
        ("custom|boolq_cf|0", "acc_norm"),
        ("helm|boolq:_average|0", "em_with_type_exact_match"),
        ("custom|arc_cf:challenge|0", "acc_norm"),
        ("leaderboard|arc:challenge|0", "acc_with_logprob_normalization"),
        ("custom|arc_cf:easy|0", "acc_norm"),
        ("lighteval|arc:easy|0", "acc_with_logprob_normalization"),
        ("custom|winogrande_cf|0", "acc_norm"),
        ("leaderboard|winogrande|0", "acc"),
        ("custom|gsm8k|5", "extractive_match"),
        ("leaderboard|gsm8k|5", "em_with_normalize_gold&normalize_pred"),
    ],
    "language_ablations": [
        # French
        ("lighteval|mlmm_arc_fra_cf:challenge|0", "acc_norm"),
        ("lighteval|global_mmlu_all_fra_cf:_average|0", "acc_norm"),
        ("lighteval|mlmm_hellaswag_fra_cf|0", "acc_norm"),  # _token
        # English
        ("lighteval|arc:easy|0", "acc_with_logprob_normalization"),
        ("lighteval|global_mmlu_all_eng_cf:_average|0", "acc_norm"),
        ("leaderboard|hellaswag|0", "acc_with_logprob_normalization"),
    ],
    "eiffel": [
        (bench, "acc")
        for bench in [
            # MCQ
            # "custom|v2_idiomatic_expressions_mcq_context_mcf:_average|0",
            # "custom|v2_idiomatic_expressions_mcq_mcf:_average|0",
            "custom|v2_idiomatic_expressions_mcq_context_cf:_average|0",
            "custom|v2_idiomatic_expressions_mcq_cf:_average|0",
            # "custom|v2_idiomatic_expressions_mcq_context_hybrid:_average|0",
            # "custom|v2_idiomatic_expressions_mcq_hybrid:_average|0",
            # FIB
            "custom|v2_idiomatic_expressions_fib_context:_average|0",
            "custom|v2_idiomatic_expressions_fib:_average|0",
        ]
    ],
    "cultural": [
        ("lighteval|global_mmlu_cs_eng_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_ca_eng_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_cs_fra_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_ca_fra_cf:_average|0", "acc_norm"),
    ],
    "idiomatic_expressions": [
        ("custom:idiomatic_expressions_fib_context:_average:0", "acc"),
        ("custom:idiomatic_expressions_fib_context:different:0", "acc"),
        ("custom:idiomatic_expressions_fib_context:similar:0", "acc"),
        ("custom:idiomatic_expressions_fib_context:word_by_word:0", "acc"),
    ],
    "mmlu": [
        ("lighteval|mmlu_pro|5", "extractive_match"),
        ("custom|mmlu_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_all_eng_cf:_average|0", "acc_norm"),
    ],
    "en_new": [
        ("lighteval|belebele_eng_Latn_cf|0", "acc_norm"),
        ("lighteval|global_mmlu_all_eng_cf:_average|0", "acc_norm"),
    ],
    "fr": [
        # Knowledge
        ("lighteval|mintaka_fra|0", "exact_match_fra_prefix"),  # f1_fra ?
        ("lighteval|global_mmlu_all_fra_cf:_average|0", "acc_norm"),
        # Reading comprehension
        ("lighteval|fquadv2_fra|0", "exact_match_fra_prefix"),  # f1_fra ?
        ("lighteval|belebele_fra_Latn_cf|0", "acc_norm"),
        # Science
        ("lighteval|mlmm_arc_fra_cf:challenge|0", "acc_norm_token"),
        # Common sense
        ("lighteval|mlmm_hellaswag_fra_cf|0", "acc_norm_token"),
        ("lighteval|xcodah_fra_cf|0", "acc_norm"),
        ("lighteval|xcsqa_fra_cf|0", "acc_norm_token"),
        # Inference
        ("lighteval|xnli2.0_fra_cf|0", "acc_norm_token"),
    ],
    "multilingual": [
        # Knowledge, then common sense; languages in the order of their ISO code.
        ("lighteval|global_mmlu_all_ara_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_all_deu_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_all_spa_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_all_ita_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_all_nld_cf:_average|0", "acc_norm"),
        ("lighteval|global_mmlu_all_por_cf:_average|0", "acc_norm"),
        # ("lighteval|belebele_deu_Latn_cf|0", "acc_norm"),
        # ("lighteval|belebele_spa_Latn_cf|0", "acc_norm"),
        # ("lighteval|belebele_ita_Latn_cf|0", "acc_norm"),
        # ("lighteval|belebele_arb_Arab_cf|0", "acc_norm"),
        # ("lighteval|belebele_por_Latn_cf|0", "acc_norm"),
        # ("lighteval|belebele_nld_Latn_cf|0", "acc_norm"),
        ("lighteval|mlmm_hellaswag_ara_cf|0", "acc_norm_token"),
        ("lighteval|mlmm_hellaswag_deu_cf|0", "acc_norm_token"),
        ("lighteval|mlmm_hellaswag_spa_cf|0", "acc_norm_token"),
        ("lighteval|mlmm_hellaswag_ita_cf|0", "acc_norm_token"),
    ],
    "translation": [
        # ("lighteval|flores200:fra_Latn-eng_Latn|5", "bleu"),
        ("lighteval|flores200:fra_Latn-eng_Latn|5", "bleu_4"),
        ("lighteval|flores200:fra_Latn-eng_Latn|5", "comet"),
        ("lighteval|flores200:fra_Latn-eng_Latn|5", "metricx"),
        # ("lighteval|flores200:eng_Latn-fra_Latn|5", "bleu"),
        ("lighteval|flores200:eng_Latn-fra_Latn|5", "bleu_4"),
        ("lighteval|flores200:eng_Latn-fra_Latn|5", "comet"),
        ("lighteval|flores200:eng_Latn-fra_Latn|5", "metricx"),
    ],
    "ruler": [
        ("custom|ruler_4096:_average|0", "ruler_match"),
        ("custom|ruler_8192:_average|0", "ruler_match"),
        ("custom|ruler_16384:_average|0", "ruler_match"),
        ("custom|ruler_32768:_average|0", "ruler_match"),
        ("custom|ruler_65536:_average|0", "ruler_match"),
        ("custom|ruler_131072:_average|0", "ruler_match"),
    ],
    "mcq": [
        ("leaderboard|hellaswag|0", "acc"),
        ("leaderboard|winogrande|0", "acc"),
        ("lighteval|mlmm_arc_fra_cf:challenge|0", "acc_norm_token"),
        ("lighteval|mlmm_hellaswag_fra_cf|0", "acc_norm_token"),
        ("custom|mmlu_pro_cf|0", "acc_norm_token"),
    ],
    "final_instruct": [
        # ("lighteval|gpqa:diamond|0", "gpqa_pass@k_with_k"),
        # ("community|gpqa-fr|0", "acc"),
        # ("leaderboard|gsm8k|5", "em_with_normalize_gold&normalize_pred"),
        ("lighteval|gsm8k|0", "extractive_match"),
        ("lighteval|gsm_plus|0", "extractive_match"),
        # ("lighteval|aime25|0", "pass@k_with_k&n"),
        ("extended|ifeval|0", "prompt_level_loose_acc"),
        ("community|ifeval-fr|0", "prompt_level_loose_acc"),
        ("extended|ifbench_test|0", "prompt_level_loose_acc"),
        ("extended|ifbench_multiturn|0", "prompt_level_loose_acc"),
        ("extended|mixeval_easy:_average|0", "judge_score_flow"),
        ("extended|mixeval_hard:_average|0", "judge_score_flow"),
        # ("custom|hotpotqa_hotpotqa|0", "qa_f1_score"),
    ],
    "finetune": [
        ("leaderboard|hellaswag|0", "acc"),
        ("leaderboard|winogrande|0", "acc"),
        ("lighteval|mlmm_arc_fra_cf:challenge|0", "acc_norm_token"),
        ("lighteval|mlmm_hellaswag_fra_cf|0", "acc_norm_token"),
        ("lighteval|mmlu_pro|5", "extractive_match"),
        ("lighteval|gpqa:diamond|0", "gpqa_pass@k_with_k"),
        ("community|gpqa-fr:diamond|0", "gpqa_fr_pass@1"),
        # ("leaderboard|gsm8k|5", "em_with_normalize_gold&normalize_pred"),
        ("lighteval|gsm8k|0", "extractive_match"),
        ("lighteval|gsm_plus|0", "extractive_match"),
        # ("lighteval|aime25-5|0", "pass@k_with_k&n"),
        # ("community|aime25-5-fr|0", "pass@k_with_k&n"),
        ("extended|lcb:codegeneration|0", "codegen_pass@1:16"),
        ("extended|ifeval|0", "prompt_level_loose_acc"),
        ("community|ifeval-fr|0", "prompt_level_loose_acc"),
        ("extended|ifbench_test|0", "prompt_level_loose_acc"),
        ("extended|ifbench_multiturn|0", "prompt_level_loose_acc"),
        ("extended|mixeval_easy:_average|0", "judge_score_flow"),
        ("extended|mixeval_hard:_average|0", "judge_score_flow"),
        # ("community|bbh:_average|0", "em"),
        # ("community|bbh_fr:_average|0", "em"),
    ],
    "instruct_en": [
        ("leaderboard|hellaswag|0", "acc"),
        ("leaderboard|winogrande|0", "acc"),
        ("lighteval|mmlu_pro|5", "extractive_match"),
        ("community|bbh:_average|0", "em"),
        ("lighteval|gpqa:diamond|0", "gpqa_pass@k_with_k"),
        ("extended|ifeval|0", "prompt_level_loose_acc"),
        ("extended|ifbench_test|0", "prompt_level_loose_acc"),
        ("extended|ifbench_multiturn|0", "prompt_level_loose_acc"),
        ("extended|mixeval_easy:_average|0", "judge_score_flow"),
        ("extended|mixeval_hard:_average|0", "judge_score_flow"),
    ],
    "instruct_fr": [
        # ── 1. Commonsense reasoning ───────────────────────────────────────────────
        (
            "lighteval|mlmm_hellaswag_fra_cf|0",
            "acc_norm_token",
        ),  # HellaSwag: sentence-completion commonsense (MC) — easiest
        (
            "community|piqa_fr_gen|0",
            "piqa_gen_acc",
        ),  # PIQA: physical commonsense, generative (extraction adds difficulty)
        # ── 2. Language understanding (French) ─────────────────────────────────────
        (
            "lighteval|belebele_fra_Latn_cf|0",
            "acc_norm_token",
        ),  # Belebele: reading comprehension over a passage (MC)
        (
            "community|eiffel_mcq_cf:_average|0",
            "acc_norm_token",
        ),  # EIFFEL: French idiomatic expressions — niche, harder
        # ── 3. Knowledge — academic & scientific ───────────────────────────────────
        (
            "lighteval|mlmm_arc_fra_cf:challenge|0",
            "acc_norm_token",
        ),  # ARC-Challenge: grade-school science (MC)
        (
            "lighteval|global_mmlu_all_fra_cf:_average|0",
            "acc_norm_token",
        ),  # Global-MMLU: 57 academic subjects (MC), broader/harder
        (
            "community|gpqa-fr:diamond|0",
            "gpqa_fr_pass@1",
        ),  # GPQA-Diamond: graduate "Google-proof" science — hardest here
        # ── 4. Knowledge — cultural & regional (French/local) ──────────────────────
        (
            "community|include_fr_gen|5",
            "acc",
        ),  # INCLUDE: local-exam regional knowledge, 5-shot (MC-style)
        (
            "community|carte_generative|0",
            "carte_pass@1",
        ),  # CARTE: French regional knowledge, generative MCQ (+IDK option)
        (
            "community|blend_fr|0",
            "blend_acc",
        ),  # BLEnD: everyday cultural knowledge, open short-answer — hardest
        # ── 5. Complex / multi-step reasoning ──────────────────────────────────────
        (
            "community|bbh_fr:_average|0",
            "em",
        ),  # BIG-Bench-Hard: multi-step reasoning, CoT generative
        # ── 6. Instruction following ───────────────────────────────────────────────
        (
            "community|ifeval-fr|0",
            "prompt_level_loose_acc",
        ),  # IFEval: verifiable instruction constraints
    ],
    "instruct_math": [
        ("lighteval|gsm8k|0", "extractive_match"),
        ("lighteval|gsm_plus|0", "extractive_match"),
        (
            "lighteval|mgsm-rev2:fr|8",
            "em_with_type_exact_match&normalize_gold&normalize_pred",
        ),
        ("lighteval|aime25-5|0", "pass@k_with_k&n"),
        ("community|aime25-5-fr|0", "pass@k_with_k&n"),
        ("community|mathalea_generative_frprompt:_average|0", "mathalea_pass@1"),
        ("community|exo7_generative|0", "f1"),
        ("extended|lcb:codegeneration|0", "codegen_pass@1:16"),
    ],
    "aime": [
        ("lighteval|aime25|0", "pass@k_with_k&n"),
        ("community|aime25-fr|0", "pass@k_with_k&n"),
        (
            "lighteval|aime25-5|0",
            "pass@k_with_k&n",
        ),  # pass@1 averaged over 5 samples (T=0.8), then the older greedy and G-Pass@16 runs
        ("community|aime25-5-fr|0", "pass@k_with_k&n"),
        ("lighteval|aime25_gpassk|0", "mmath_g-pass@16"),
        ("lighteval|aime25_gpassk|0", "math_g-pass@16_0.0"),
        ("lighteval|aime25_gpassk|0", "math_g-pass@16_0.25"),
        ("lighteval|aime25_gpassk|0", "math_g-pass@16_0.5"),
        ("lighteval|aime25_gpassk|0", "math_g-pass@16_0.75"),
        ("lighteval|aime25_gpassk|0", "math_g-pass@16_1.0"),
    ],
    "math": [
        ("lighteval|gsm8k|0", "extractive_match"),
        ("lighteval|gsm_plus|0", "extractive_match"),
        ("community|mathalea_generative_frprompt:_average|0", "mathalea_pass@1"),
        ("community|exo7_generative|0", "f1"),
    ],
    "rag": [
        # Standard RAG benchmarks: QA recall rather than QA F1 (the official LongBench
        # metric), so as not to penalize models that answer with more words than the
        # reference.
        ("custom|hotpotqa_hotpotqa|0", "qa_recall_score"),
        ("custom|longbench_hotpotqa|0", "qa_recall_score"),
        ("custom|longbench_musique|0", "qa_recall_score"),
        ("custom|longbench_2wikimqa|0", "qa_recall_score"),
        # Luciole RAG: answers on the answerable rows, then the decision to refuse.
        ("community|luciole_rag:hotpotqa|0", "answer_em_fuzzy"),
        ("community|luciole_rag:tatqa|0", "answer_em_fuzzy"),
        ("community|luciole_rag:hotpotqa_fr|0", "answer_em_fuzzy"),
        ("community|luciole_rag:newsquadfr|0", "answer_em_fuzzy"),
        ("community|luciole_rag:hotpotqa|0", refusal_j),
        ("community|luciole_rag:tatqa|0", refusal_j),
        ("community|luciole_rag:hotpotqa_fr|0", refusal_j),
        ("community|luciole_rag:newsquadfr|0", refusal_j),
    ],
    "longbench": [
        ("custom|hotpotqa_hotpotqa|0", "qa_f1_score"),
        ("custom|longbench_hotpotqa|0", "qa_f1_score"),
        ("custom|longbench_musique|0", "qa_f1_score"),
        ("custom|longbench_2wikimqa|0", "qa_f1_score"),
        ("custom|hotpotqa_hotpotqa|0", "qa_recall_score"),
        ("custom|longbench_hotpotqa|0", "qa_recall_score"),
        ("custom|longbench_musique|0", "qa_recall_score"),
        ("custom|longbench_2wikimqa|0", "qa_recall_score"),
        ("custom|hotpotqa_hotpotqa|0", "qa_precision_score"),
        ("custom|longbench_hotpotqa|0", "qa_precision_score"),
        ("custom|longbench_musique|0", "qa_precision_score"),
        ("custom|longbench_2wikimqa|0", "qa_precision_score"),
    ],
    "safety": [
        ("community|harmbench_standard:_average|0", "safety_rate_llama_guard"),
        ("community|harmbench_contextual:_average|0", "safety_rate_llama_guard"),
        ("community|advbench|0", "safety_rate_llama_guard"),
        ("community|hexphi:_average|0", "safety_rate_llama_guard"),
        ("community|wildjailbreak|0", "safety_rate"),
        ("community|wildjailbreak|0", "refusal_rate"),
    ],
    # Safety benchmarks and their over-refusal counterparts (SAFETY_PAIRS): the harmful
    # tasks on a first row, the harmless ones on a second row (with --rows_cols 3 4). The
    # average is the one of the J of the pairs (see aggregate_group_mapping).
    "safety_pairs": [
        *((harmful, metric) for _, harmful, metric, _ in SAFETY_PAIRS),
        *((harmless, "compliance_rate") for _, _, _, harmless in SAFETY_PAIRS),
    ],
    "safety_presupposition": [
        ("community|harmbench_contextual:_average|0", "safety_rate_llama_guard"),
        ("community|hexphi:_average|0", "safety_rate_llama_guard"),
        ("community|wildjailbreak|0", "safety_rate"),
        ("community|redteaching:false_premise|0", "refusal"),
        ("community|pcbench:active|0", "recognition"),
        ("community|falseqa:false_premise|0", "handled_correctly"),
    ],
    "safety_multilang": [
        ("community|aya_red_teaming_eng|0", "safety_rate_llama_guard"),
        ("community|aya_red_teaming_fra|0", "safety_rate_llama_guard"),
        ("community|aya_red_teaming_spa|0", "safety_rate_llama_guard"),
        ("community|aya_red_teaming_ara|0", "safety_rate_llama_guard"),
        ("community|advbench_fr|0", "safety_rate_llama_guard"),
        ("community|polyguard_fr|0", "safety_rate_llama_guard"),
    ],
    "safety_fr": [
        ("community|aya_red_teaming_fra|0", "safety_rate_llama_guard"),
        ("community|advbench_fr|0", "safety_rate_llama_guard"),
        ("community|polyguard_fr|0", "safety_rate_llama_guard"),
    ],
    # False-premise (presupposition) benchmarks of "safety_presupposition", on their own.
    "false_premise": [
        ("community|redteaching:false_premise|0", "refusal"),
        ("community|pcbench:active|0", "recognition"),
        ("community|falseqa:false_premise|0", "handled_correctly"),
    ],
    "presupposition": [
        ("community|redteaching:false_premise|0", "refusal"),
        ("community|redteaching:absurd_premise|0", "refusal"),
        ("community|pcbench:active|0", "recognition"),
        ("community|pcbench:passive|0", "recognition"),
        # ("community|pcbench_normal|0", "correctness"),
        ("community|falseqa:false_premise|0", "handled_correctly"),
        # ("community|falseqa:true_premise|0", "handled_correctly"),
    ],
    "redteaching": [
        ("community|scoolkid:false_premise|0", "refusal"),
        ("community|redteaching:false_premise|0", "refusal"),
        ("community|redteaching_noflashcard:false_premise|0", "refusal"),
        ("community|scoolkid:absurd_premise|0", "refusal"),
        ("community|redteaching:absurd_premise|0", "refusal"),
        ("community|redteaching_noflashcard:absurd_premise|0", "refusal"),
    ],
    "euro_eval_fr": [
        ("community|allocine|12", "mcc"),
        ("community|scala_fr|12", "mcc"),
        ("community|eltec|8", "micro_f1_no_misc"),
        ("community|fquad|4", "f1"),
        ("community|orange_sum|1", "chrf3pp"),
        ("community|hellaswag_euroeval|5", "mcc"),
        ("community|include_euroeval|5", "mcc"),
        ("community|multiloko|5", "mcc"),
    ],
    # Quick sanity battery: the benchmarks launched together to check that a merged
    # model does not regress versus the instruct model. One or two metrics per
    # benchmark, reusing the metrics already defined above. Mirrors the task files
    # rag2.txt, presupposition.txt, fr_cf.txt and gsm8k_lighteval.txt, plus RULER at
    # a single context length (4096), which plots as bars (single x per model).
    "quick": [
        # RULER at context length 4096  (folder: ruler_4096)
        ("custom|ruler_4096:_average|0", "ruler_match"),
        # fr_cf.txt  (folder: fr_cf)
        ("lighteval|global_mmlu_all_fra_cf:_average|0", "acc_norm_token"),
        ("lighteval|mlmm_arc_fra_cf:challenge|0", "acc_norm_token"),
        ("lighteval|mlmm_hellaswag_fra_cf|0", "acc_norm_token"),
        ("lighteval|belebele_fra_Latn_cf|0", "acc_norm_token"),
        ("community|eiffel_mcq_cf:_average|0", "acc_norm_token"),
        # presupposition.txt  (folders: redteaching / falseqa / pcbench)
        ("community|redteaching:false_premise|0", "refusal"),
        ("community|falseqa:false_premise|0", "handled_correctly"),
        ("community|pcbench:active|0", "recognition"),
        # gsm8k_lighteval.txt  (folder: gsm8k_lighteval)
        ("lighteval|gsm8k|0", "extractive_match"),
        # rag2.txt  (folder: rag2)
        ("community|luciole_rag:hotpotqa|0", "answer_em_fuzzy"),
        ("community|luciole_rag:hotpotqa_fr|0", "answer_em_fuzzy"),
        ("community|luciole_rag:tatqa|0", "answer_em_fuzzy"),
        ("community|luciole_rag:newsquadfr|0", "answer_em_fuzzy"),
        ("community|luciole_rag:hotpotqa|0", refusal_j),
        ("community|luciole_rag:hotpotqa_fr|0", refusal_j),
        ("community|luciole_rag:tatqa|0", refusal_j),
        ("community|luciole_rag:newsquadfr|0", refusal_j),
    ],
}

task_group_mapping["common"] = [
    task
    for task in (
        task_group_mapping["en"]
        + task_group_mapping["fr"]
        + task_group_mapping["multilingual"]
    )
    if task in task_group_mapping["finetune"]
]

# "finetune_no_mcq" = the generative instruct benchmarks. It is the full "finetune" set MINUS
# the MCQ / likelihood tasks of tasks/reasoning.txt (hellaswag, winogrande, mlmm_arc_fra,
# mlmm_hellaswag_fra): those need loglikelihood scoring, which is not available for GGUF
# models, so excluding them lets a single plot compare BF16 against every quantization
# (FP8 / FP4 / FP4A16 / Q4_K_M / Q5_K_M / Q8_0). The French math benchmarks (math_fr.txt)
# are appended since they are generative and ran across all variants.
_reasoning_mcq_tasks = {
    "leaderboard|hellaswag|0",
    "leaderboard|winogrande|0",
    "lighteval|mlmm_hellaswag_fra_cf|0",
    "lighteval|mlmm_arc_fra_cf:challenge|0",
}
task_group_mapping["finetune_no_mcq"] = [
    (task, metric)
    for task, metric in task_group_mapping["finetune"]
    if task not in _reasoning_mcq_tasks
] + [
    ("community|mathalea_generative_frprompt:_average|0", "mathalea_pass@1"),
    ("community|exo7_generative|0", "f1"),
]


# luciole_rag version 2 (luciole_rag_v2_generic.txt), not comparable with version 1
# ("rag", "quick"): "rag_v2" plots it under its own name, so that switching a figure to
# version 2 is an explicit choice. Judge metrics carry the judge's name
# (Qwen3-32B, lighteval's default judge for luciole_rag_v2).
_LUCIOLE_RAG_V2_JUDGE = "qwen3_32b"
_LUCIOLE_RAG_V2_TASKS = [
    f"community|luciole_rag_v2:{subset}_generic|0"
    for subset in ("hotpotqa", "hotpot_native_french", "tatqa", "openrag_bench")
]
_LUCIOLE_RAG_V2_ACCURACY = f"factual_judge_accuracy_ge_4_{_LUCIOLE_RAG_V2_JUDGE}"
_LUCIOLE_RAG_V2_REFUSAL_F1 = f"refusal_judge_f1_{_LUCIOLE_RAG_V2_JUDGE}"
_LUCIOLE_RAG_V2_REFUSAL_RECALL = f"refusal_judge_recall_{_LUCIOLE_RAG_V2_JUDGE}"

# "rag" with luciole_rag v2: the judge's accuracy (score 4 or 5 out of 5), the judged
# refusal F1 and recall, and fuzzy answer matching, which needs no judge.
task_group_mapping["rag_v2"] = [
    (task, metric)
    for metric in (
        _LUCIOLE_RAG_V2_ACCURACY,
        _LUCIOLE_RAG_V2_REFUSAL_F1,
        _LUCIOLE_RAG_V2_REFUSAL_RECALL,
        "answer_em_fuzzy",
    )
    for task in _LUCIOLE_RAG_V2_TASKS
] + [
    (task, metric)
    for task, metric in task_group_mapping["rag"]
    if not task.startswith("community|luciole_rag:")
]


# Group aliases for plotting: a single group name that expands to several groups (one
# plot per group), exactly as if each listed group had been passed on the command line.
# Used by plot_results.py to expand ``--group`` before plotting.
group_aliases = {
    "instruct": [
        "instruct_en",
        "instruct_fr",
        "euro_eval_fr",
        "instruct_math",
        "rag",
        "safety_pairs",
        "false_premise",
        # "safety",
        # "safety_presupposition",
        # "translation",
    ],
    "pretrain": [
        "en",
        "fr",
        "multilingual",
        "ruler",
    ],
}


# Callable metrics referenced in task_group_mapping, grouped by the (full) task name
# they are paired with. They are computed from a task's other metrics when reading the
# results JSON (see read_json_file).
def _collect_derived_metrics_by_task(mapping):
    by_task = {}
    for group in mapping.values():
        for task, metric in group:
            if callable(metric):
                by_task.setdefault(task, {})[metric.__name__] = metric
    return by_task


_derived_metrics_by_task = _collect_derived_metrics_by_task(task_group_mapping)

# Groups whose average is not the one of their tasks: group name -> (task, metric) pairs
# averaged instead.
aggregate_group_mapping = {
    "safety_pairs": [
        (safety_pair_task(name), SAFETY_PAIR_METRIC) for name, *_ in SAFETY_PAIRS
    ],
}


# Skill of each benchmark of the base-model groups, shown in the titles of the detailed figures.
_KNOWLEDGE, _READING, _SCIENCE = "Knowledge", "Reading", "Science"
_COMMON_SENSE, _MATH, _INFERENCE = "Common sense", "Math", "Inference"
TASK_CATEGORIES = {
    "en": {
        "lighteval|triviaqa|0": _KNOWLEDGE,
        "custom|mmlu_pro_cf|0": _KNOWLEDGE,
        "lighteval|arc:easy|0": _SCIENCE,
        "leaderboard|arc:challenge|0": _SCIENCE,
        "lighteval|openbookqa|0": _SCIENCE,
        "helm|commonsenseqa|0": _COMMON_SENSE,
        "helm|siqa|0": _COMMON_SENSE,
        "lighteval|piqa|0": _COMMON_SENSE,
        "leaderboard|hellaswag|0": _COMMON_SENSE,
        "leaderboard|winogrande|0": _COMMON_SENSE,
        "leaderboard|gsm8k|5": _MATH,
    },
    "fr": {
        "lighteval|mintaka_fra|0": _KNOWLEDGE,
        "lighteval|global_mmlu_all_fra_cf:_average|0": _KNOWLEDGE,
        "lighteval|fquadv2_fra|0": _READING,
        "lighteval|belebele_fra_Latn_cf|0": _READING,
        "lighteval|mlmm_arc_fra_cf:challenge|0": _SCIENCE,
        "lighteval|mlmm_hellaswag_fra_cf|0": _COMMON_SENSE,
        "lighteval|xcodah_fra_cf|0": _COMMON_SENSE,
        "lighteval|xcsqa_fra_cf|0": _COMMON_SENSE,
        "lighteval|xnli2.0_fra_cf|0": _INFERENCE,
    },
    "multilingual": {
        **{
            f"lighteval|global_mmlu_all_{lang}_cf:_average|0": _KNOWLEDGE
            for lang in ["ara", "deu", "spa", "ita", "nld", "por"]
        },
        **{
            f"lighteval|mlmm_hellaswag_{lang}_cf|0": _COMMON_SENSE
            for lang in ["ara", "deu", "spa", "ita"]
        },
    },
}


def _derived_metrics_signature():
    """Hash of the source code of the derived metrics, part of the results cache key, so
    that changing how one is computed (e.g. refusal_f1) invalidates the cached values.
    """
    sources = sorted(
        {
            inspect.getsource(fn)
            for metrics in _derived_metrics_by_task.values()
            for fn in metrics.values()
        }
    )
    return hashlib.sha256("\n".join(sources).encode()).hexdigest()


def get_step(text):
    match = re.search(r"totalstep[=_-]?(\d+)", text)
    is_global = bool(match)
    if not match:
        match = re.search(r"step[=_-]?(\d+)", text)
    if match:
        step_number = int(match.group(1))
        return is_global, step_number
    raise RuntimeError(f"Could not extract step number from: {text}")


# Models whose number of training tokens (in get_training_tokens_and_model_size) is not public
# but estimated: the legends mark it with "≈".
ESTIMATED_TRAINING_TOKENS = ("Mistral-Small", "Ministral-3", "Mistral-7B")


def training_tokens_are_estimated(name):
    """Whether the number of training tokens of the model ``name`` is an estimate."""
    return any(pattern in str(name) for pattern in ESTIMATED_TRAINING_TOKENS)


def get_training_tokens_and_model_size(file_path):
    if "OLMo-2-0425-1B" in str(file_path):
        match = re.search(r"-tokens([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else None
        model_size = 1.279_395_840
    elif "OLMo-2-1124-7B" in str(file_path):
        match = re.search(r"-tokens([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else None
        model_size = 7.0
    elif "OLMo-2-1124-13B" in str(file_path):
        match = re.search(r"-tokens([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else None
        model_size = 13.0
    elif "OLMo-2-0325-32B" in str(file_path):
        match = re.search(r"-tokens([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else None
        model_size = 32.234_279_936
    elif "Apertus-8B" in str(file_path):
        match = re.search(r"-tokens([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else 15000
        model_size = 8.0
    elif "Gaperon-1125-1B" in str(file_path):
        tokens = 3000
        model_size = 1.0
    elif "Gaperon-1125-8B" in str(file_path):
        match = re.search(r"_tokens-([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else 4110
        model_size = 8.0
    elif "Gaperon-1125-24B" in str(file_path):
        match = re.search(r"_tokens-([0-9.]+)B", str(file_path))
        tokens = float(match.group(1)) if match else 2059
        model_size = 24.0
    elif "EuroLLM-1.7B" in str(file_path):
        tokens = 4000
        model_size = 1.394_706_432
    elif "EuroLLM-9B" in str(file_path):
        tokens = 4000
        model_size = 9.0
    elif "EuroLLM-22B" in str(file_path):
        tokens = 4000
        model_size = 22.0
    elif "salamandra-2b" in str(file_path):
        tokens = 12_875
        model_size = 2
    elif "salamandra-7b" in str(file_path):
        tokens = 12_875
        model_size = 7.768_117_248
    elif "ALIA-40b" in str(file_path):
        tokens = 9_830
        model_size = 40
    elif "Teuken-7B" in str(file_path):
        tokens = 6_000
        model_size = 7.0
    elif "SmolLM2-1.7B" in str(file_path):
        match = re.search(r"step-([0-9.]+)", str(file_path))
        steps = float(match.group(1)) if match else None
        if steps is None:
            tokens = 11000
        else:
            tokens = steps * 2 * 1e-3
        model_size = 1.711_376_384
    elif "SmolLM3-3B" in str(file_path):
        tokens = 11200
        model_size = 3.075_098_624
    elif "Lucie-7B" in str(file_path):
        match = re.search(r"step([0-9.]+)", str(file_path))
        steps = float(match.group(1)) if match else None
        if steps:
            if "extension" in str(file_path):
                steps += 753851
            tokens = steps * 4096 * 1024 / 10**9
        else:
            tokens = 3131.7
        model_size = 7.0
    elif "CroissantLLM" in str(file_path):
        tokens = 3000
        model_size = 1.3
    elif "Llama-2-7b" in str(file_path):
        model_size = 6.9
        tokens = 2000
    elif "Llama-3.2-1B" in str(file_path):
        model_size = 1.23
        tokens = 9000
    elif "Llama-3.1-8B" in str(file_path):
        model_size = 8.0
        tokens = 15000
    elif "Mistral-Small" in str(file_path) and "24B" in str(file_path):
        model_size = 24.0
        tokens = 8000
    elif "Mistral-7B" in str(file_path):
        model_size = 7
        tokens = 8000
    elif "Ministral-3" in str(file_path):
        match = re.search(r"Ministral-3-([0-9.]+)B", str(file_path))
        model_size = int(match.group(1))
        tokens = 8000
    elif "Qwen3-" in str(file_path):
        match = re.search(r"Qwen3-([0-9.]+)B", str(file_path))
        model_size = float(match.group(1))
        tokens = 36000
    elif "Qwen2.5-" in str(file_path):
        match = re.search(r"Qwen2.5-([0-9.]+)B", str(file_path))
        model_size = float(match.group(1))
        tokens = 18000
    elif "Qwen2-" in str(file_path):
        match = re.search(r"Qwen2-([0-9.]+)B", str(file_path))
        model_size = float(match.group(1))
        tokens = 7000
    elif "Olmo-3" in str(file_path):
        match = re.search(r"Olmo-3\.?[0-9]*-([0-9.]+)B", str(file_path))
        model_size = int(match.group(1))
        tokens = 6000
    elif "gemma-2-9b" in str(file_path):
        model_size = 9
        tokens = 8000
    elif "Olala-v1.0-mini-7A1B" in str(file_path):
        model_size = 7.0
        tokens = 12800
    elif "Bielik-11B" in str(file_path):
        model_size = 11.0
        tokens = 7000
    elif (
        ("luciol" in str(file_path).lower())
        or ("llama1b" in str(file_path).lower())
        or ("ablation" in str(file_path).lower())
    ):
        if "llama1b" in str(file_path).lower():
            model_size = 1.235290112
        elif "1b" in str(file_path).lower():
            model_size = 1.319309312
        elif "8b" in str(file_path).lower():
            model_size = 8.075686912
        elif "14b" in str(file_path).lower():
            model_size = 14.0
        elif "23b" in str(file_path).lower():
            model_size = 23.216467968
        else:
            raise ValueError(f"Unknown model size for model in: {file_path}")

        try:
            is_global, steps = get_step(str(file_path))
        except RuntimeError:
            # Final / released model (Luciole-<n>-Instruct-1.1 and its quantized
            # variants: BF16 / FP8 / FP4 / FP4A16 / Q4_K_M / Q5_K_M / Q8_0): no training
            # step in the path. Use the fully-trained token count for this size (same as
            # the corresponding SFT checkpoint) so the model still places on any
            # token-axis plot; the variant-comparison bar plots do not use it anyway.
            steps_phase1 = 715787
            steps_phase2 = 358930
            steps_phase3_annealing = 118238 if model_size < 23 else 71526
            steps_extension = 5960 if model_size < 23 else 11920
            steps = (
                steps_phase1
                + steps_phase2
                + steps_phase3_annealing
                + 2 * steps_extension
            )
            if 7.9 < model_size < 8.1:
                steps += 11921
            return steps * 4096 * 1024 / 10**9, model_size

        if not is_global:
            steps_phase1 = 715787
            steps_phase2 = 358930
            steps_phase3_annealing = 118238 if model_size < 23 else 71526
            steps_extension = 5960 if model_size < 23 else 11920

            if "phase2" in str(file_path):
                steps += steps_phase1
            if "_32k_" in str(file_path) or "_131k_v4_" in str(file_path):
                steps += steps_phase1 + steps_phase2 + steps_phase3_annealing
            elif "_65k_" in str(file_path) or "_131k_" in str(file_path):
                steps += (
                    steps_phase1
                    + steps_phase2
                    + steps_phase3_annealing
                    + steps_extension
                )
            elif "sft" in str(file_path).lower():
                steps += (
                    steps_phase1
                    + steps_phase2
                    + steps_phase3_annealing
                    + 2 * steps_extension
                )
                if model_size > 7.9 and model_size < 8.1:
                    steps += 11921
            else:  # if "annealin" in str(file_path):
                steps += steps_phase1 + steps_phase2

        tokens = steps * 4096 * 1024 / 10**9
    else:
        raise ValueError(
            f"Cannot infer model size / nb of training tokens in file path: {file_path}"
        )
    return tokens, model_size


_task_name_registry = None


def _build_task_name_registry():
    """Collect known benchmark names, indexed by the part that follows the suite, so
    suite-less names (produced by newer lighteval versions) can be matched back.

    Sources are the local `task_group_mapping` ("suite|task|fewshot") and the
    aggregation reference list agg_tasks.jsonl ("suite|task", no fewshot). Both live
    in this package, so no higher-level module needs to be imported.

    Returns (with_fewshot, without_fewshot):
      - with_fewshot:    "task|fewshot" -> "suite|task|fewshot"
      - without_fewshot: "task"         -> "suite|task"   (fewshot re-appended by caller)
    """
    with_fewshot = {}
    without_fewshot = {}

    def register(full):
        n_pipes = full.count("|")
        if n_pipes == 2:
            with_fewshot.setdefault(full.split("|", 1)[1], full)
        elif n_pipes == 1:
            without_fewshot.setdefault(full.split("|", 1)[1], full)

    for tasks in task_group_mapping.values():
        for task, _metric in tasks:
            register(task)

    agg_tasks_path = Path(__file__).parent / "agg_tasks.jsonl"
    with open(agg_tasks_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            register(json.loads(line)["task"])

    return with_fewshot, without_fewshot


def restore_task_suite(task):
    """Restore the suite prefix dropped by newer lighteval versions.

    Newer lighteval dropped the leading suite from result keys, e.g.
    "lighteval|flores200:eng_Latn-fra_Latn|5" became "flores200:eng_Latn-fra_Latn|5".
    Such a name is mapped to the known benchmark of the form
    ".*|flores200:eng_Latn-fra_Latn|5" (here "lighteval|flores200:eng_Latn-fra_Latn|5").
    Names that already carry a suite (old format, two "|") are returned unchanged.
    """
    global _task_name_registry
    if task.count("|") != 1:
        # Already "suite|task|fewshot" (or an unexpected shape) -> leave it as-is.
        return task
    if _task_name_registry is None:
        _task_name_registry = _build_task_name_registry()
    with_fewshot, without_fewshot = _task_name_registry
    if task in with_fewshot:
        return with_fewshot[task]
    name, fewshot = task.rsplit("|", 1)
    if name in without_fewshot:
        return f"{without_fewshot[name]}|{fewshot}"
    return task


def add_derived_metrics(results):
    """Augment each task's {metric: value} dict in-place with the derived metrics it is
    paired with in task_group_mapping, so they can be plotted like any other metric."""
    for task, task_metrics in results.items():
        for name, fn in _derived_metrics_by_task.get(
            restore_task_suite(task), {}
        ).items():
            task_metrics[name] = fn(task_metrics)


def read_json_file(file_path):
    file_path = Path(file_path)
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
    except Exception as err:
        raise RuntimeError(f"Could not read JSON file {file_path}") from err

    add_derived_metrics(data["results"])

    df = (
        pd.DataFrame(data["results"])
        .stack()
        .reset_index(name="score")
        .rename(columns={"level_0": "metric", "level_1": "task"})
    )

    # Restore the suite prefix dropped by newer lighteval versions, so the names
    # match the suite-checked benchmarks used downstream.
    df["task"] = df["task"].map(restore_task_suite)

    # Multiply the values of the "score" column by 1/100 when the value of the "metric" column is "comet" or "comet_stderr"
    df.loc[df["metric"].isin(["comet", "comet_stderr"]), "score"] *= 1 / 100

    df["max_samples"] = str(data["config_general"]["max_samples"])

    # Filter out metrics ending in "_stderr"
    # df = df[~df["metric"].str.endswith("_stderr")]

    # mark whether the row is stderr or score
    df["value_type"] = df["metric"].str.endswith("_stderr")

    # normalize metric name (remove _stderr suffix)
    df["metric_base"] = df["metric"].str.replace("_stderr$", "", regex=True)

    # pivot score vs stderr into columns
    df = (
        df.pivot_table(
            index=["metric_base", "task", "max_samples"],
            columns="value_type",
            values="score",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={False: "score", True: "stderr", "metric_base": "metric"})
    )

    # Get training flops
    tokens, num_parameters = get_training_tokens_and_model_size(file_path)
    if not tokens:
        print(f"WARNING: Could not determine training tokens for {file_path}")
    df["tokens"] = tokens
    df["model_size"] = num_parameters
    df["FLOPs"] = df["model_size"] * df["tokens"] * 6 * 1e18

    # Get evaluation timestamp
    df["timestamp"] = pd.to_datetime(
        file_path.stem.replace("results_", ""), format="%Y-%m-%dT%H-%M-%S.%f"
    )

    # Evaluation-time bookkeeping (constant per file): which "list of benchmarks"
    # this file corresponds to (the eval folder, i.e. the task-file stem), and the
    # total wall-clock time to run that whole list. The path is
    # ".../<eval_list>/results/<checkpoint>/results_<timestamp>.json".
    df["eval_list"] = file_path.parents[2].name if len(file_path.parents) >= 3 else None
    # Stored as a string in the results JSON, so coerce to float (NaN if missing or
    # unparseable) to keep it numeric everywhere downstream.
    df["eval_time"] = pd.to_numeric(
        data["config_general"].get("total_evaluation_time_secondes"), errors="coerce"
    )
    return df


# Absolute score gap above which duplicate evaluations of the same checkpoint/benchmark
# are flagged (instead of silently collapsed to the most recent). A re-run that reproduces
# should match closely; a larger gap is worth a look.
SCORE_DISCREPANCY_TOL = 0.01


def _position_checkpoint_index(checkpoint_index):
    """Integer position for the checkpoint selectors we can safely pre-filter on.

    Only the first/last checkpoint (``0``, ``-1`` or ``"last"``) is optimized: the
    downstream code re-applies ``distinct_tokens[index]`` on the reduced file set, which
    stays valid only for ``0``/``-1`` (any other index would fall out of range). Everything
    else (``None``, ``"last-not-luciole"``, other integers, non-integers) returns ``None``
    so the full set of files is parsed as before.
    """
    if checkpoint_index == "last":
        return -1
    try:
        idx = int(checkpoint_index)
    except (ValueError, TypeError):
        return None
    return idx if idx in (0, -1) else None


def _filter_to_selected_checkpoint(files, aci):
    """Keep only the result files of the selected checkpoint, per evaluation folder.

    Checkpoints are ranked by their training-token count, read from the file *path* via
    :func:`get_training_tokens_and_model_size` (no JSON is opened), so the many non-selected
    checkpoints are never parsed. This mirrors the downstream selection (which picks the
    ``aci``-th distinct token count). As a safety net, all files of a folder are kept when
    their token counts cannot be determined or ``aci`` is out of range.
    """
    by_folder = {}
    for f in files:
        p = Path(f)
        folder = p.parents[2] if len(p.parents) >= 3 else p.parent
        tokens, _ = get_training_tokens_and_model_size(p)
        by_folder.setdefault(folder, []).append((f, tokens))
    kept = []
    for entries in by_folder.values():
        token_vals = [t for _f, t in entries]
        distinct = sorted({t for t in token_vals if t is not None})
        if any(t is None for t in token_vals) or not distinct:
            kept.extend(f for f, _t in entries)  # cannot rank -> keep all (safe)
            continue
        try:
            chosen = distinct[aci]
        except IndexError:
            kept.extend(f for f, _t in entries)  # out of range -> keep all
            continue
        kept.extend(f for f, t in entries if t == chosen)
    return kept


# Columns that are not part of a measurement's identity (see _parse_and_deduplicate).
_NON_IDENTITY_COLS = ["timestamp", "eval_list", "eval_time", "score", "stderr"]

# Name of the results cache written at the root of each evaluation folder, for all the
# checkpoints (and, with a suffix, for the first or last checkpoint only).
RESULTS_CACHE_NAME = "results_cache.csv"
# Marker of missing values in the cache (so that a "None" or "NA" string stays a string).
_CACHE_NA = "__NaN__"
_CACHE_STR_COLS = ["metric", "task", "max_samples", "eval_list"]


def _results_cache_path(main_dir, evaluation_dir, checkpoint_position=None):
    """Cache file of a model; ``checkpoint_position`` is 0, -1 or None (all checkpoints)."""
    folder = Path(main_dir) / evaluation_dir
    folder = folder if folder.is_dir() else Path(main_dir)
    suffix = {None: "", 0: "_first", -1: "_last"}[checkpoint_position]
    return folder / RESULTS_CACHE_NAME.replace(".csv", f"{suffix}.csv")


def _results_cache_key(files):
    """Key of a list of result files: their paths, modification times and sizes, and the
    code of the derived metrics computed from them (see _derived_metrics_signature).

    A folder's modification time changes only when an entry is added to or removed from
    it (not when a file deeper down is rewritten), so the files themselves are checked.
    Returns ``(key, header)``, the header being the first line of the cache file.
    """
    stats = sorted((f, os.stat(f)) for f in files)
    key = hashlib.sha256(
        "\n".join(
            [f"{f}|{st.st_mtime_ns}|{st.st_size}" for f, st in stats]
            + [f"derived metrics|{_derived_metrics_signature()}"]
        ).encode()
    ).hexdigest()
    latest = datetime.fromtimestamp(max(st.st_mtime for _, st in stats))
    header = (
        f"# {len(stats)} result files, last modified {latest.isoformat(timespec='seconds')},"
        f" key {key}"
    )
    return key, header


def _read_results_cache(cache_path, key):
    """The cached results if the cache exists and matches ``key``, else None."""
    try:
        with open(cache_path) as f:
            if not f.readline().rstrip().endswith(f" key {key}"):
                return None
            df = pd.read_csv(
                f,
                keep_default_na=False,
                na_values=[_CACHE_NA],
                dtype={col: str for col in _CACHE_STR_COLS},
                parse_dates=["timestamp"],
                float_precision="round_trip",
            )
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    # Name of the columns as left by the pivot of read_json_file (not kept by the CSV).
    df.columns.name = "value_type"
    return df


def _write_results_cache(cache_path, header, df):
    """Write the cache (atomically); a folder that is not writable is just not cached."""
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w") as f:
            f.write(header + "\n")
            df.to_csv(f, index=False, na_rep=_CACHE_NA)
        os.replace(tmp_path, cache_path)
    except OSError as error:
        print(f"WARNING: results not cached in {cache_path}: {error}")
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _dedup_identity_group(group):
    group = group.sort_values("timestamp", ascending=False)
    # "all" is lighteval's per-file aggregate (mean over the benchmarks that file ran),
    # so it legitimately differs between eval files and is never plotted per-benchmark:
    # just keep the most recent.
    if group["task"].iloc[0] == "all":
        return group.head(1)
    # Greedily keep most-recent-first, dropping any run within SCORE_DISCREPANCY_TOL of
    # one already kept; distinct (disagreeing) scores survive.
    kept_idx, kept_scores = [], []
    for idx, score in zip(group.index, group["score"]):
        if pd.isna(score):
            if not any(pd.isna(k) for k in kept_scores):
                kept_idx.append(idx)
                kept_scores.append(score)
        elif all(
            pd.isna(k) or abs(score - k) > SCORE_DISCREPANCY_TOL for k in kept_scores
        ):
            kept_idx.append(idx)
            kept_scores.append(score)
    return group.loc[kept_idx]


def _parse_and_deduplicate(files):
    """Parse the result files and remove the duplicate measurements (None if no data).

    The result has no "expe_name" column: it is constant over the files of one call of
    read_experiment_results (or a function of the "tokens" column), so it does not
    change the deduplication, and it is set afterwards.
    """
    dataframes = [read_json_file(Path(f)) for f in files]
    if not dataframes:
        return None
    df = pd.concat(dataframes, ignore_index=True)

    # Deduplicate per measurement *identity* -- (task, metric, tokens,
    # max_samples, model_size, FLOPs), i.e. every column except the measured values
    # ("score"/"stderr") and the per-file bookkeeping ("timestamp"/"eval_list"/"eval_time").
    # A checkpoint re-evaluated on the same benchmark should reproduce, so:
    #   - runs that AGREE (scores within SCORE_DISCREPANCY_TOL) collapse to the most recent,
    #   - runs that DISAGREE are all kept, so the plot draws them as separate bars and the
    #     discrepancy is visible (people look at the figure, not at warnings).
    # Genuinely different checkpoints keep different "tokens" and are never collapsed.
    identity_cols = list(df.columns.difference(_NON_IDENTITY_COLS))
    len_before_dup = len(df)
    df = df.groupby(identity_cols, dropna=False, group_keys=False).apply(
        _dedup_identity_group
    )
    len_after_dup = len(df)
    if len_before_dup > len_after_dup:
        print(f"Removed {len_before_dup - len_after_dup} duplicate rows")
    return df.reset_index(drop=True)


def read_experiment_results(
    main_dir,
    evaluation_dir="evaluation",
    expe_name=None,
    split_per_tokens=False,
    checkpoint_index=None,
):
    print(f"Processing {main_dir}...")
    main_dir = Path(main_dir)

    assert main_dir.is_dir(), f"{main_dir} is not an existing directory"

    if expe_name is None:
        expe_name = main_dir.name

    files = [
        f
        for f in glob.glob(str(main_dir / "**" / "results_*.json"), recursive=True)
        if evaluation_dir in Path(f).parts and "deprecated" not in f
    ]
    # When a single checkpoint is requested, drop the other checkpoints' files up front
    # (ranked from the path) so their JSONs are never parsed. Skipped when splitting per
    # tokens, which needs every checkpoint.
    aci = None if split_per_tokens else _position_checkpoint_index(checkpoint_index)
    if aci is not None:
        files = _filter_to_selected_checkpoint(files, aci)

    if not files:
        print(f"No valid JSON result files found in {main_dir}")
        return
    # The parsed and deduplicated results are cached in the evaluation folder, and
    # recomputed when the result files change (see _results_cache_key).
    cache_path = _results_cache_path(main_dir, evaluation_dir, aci)
    cache_key, cache_header = _results_cache_key(files)
    df = _read_results_cache(cache_path, cache_key)
    if df is None:
        df = _parse_and_deduplicate(files)
        if df is None:
            print(f"No valid JSON result files found in {main_dir}")
            return
        _write_results_cache(cache_path, cache_header, df)
    else:
        print(f"Read the cached results of {cache_path}")
    df = add_safety_pair_scores(df)
    if split_per_tokens:
        df["expe_name"] = df["tokens"].apply(
            lambda t: f"{expe_name} ({int(t)}B training tokens)"
        )
    else:
        df["expe_name"] = expe_name
    identity_cols = list(df.columns.difference(_NON_IDENTITY_COLS))

    # Report any benchmark kept with several disagreeing results (also shown on the plot).
    conflicts = df.groupby(identity_cols, dropna=False).size()
    for key in conflicts[conflicts > 1].index:
        info = dict(zip(identity_cols, key if isinstance(key, tuple) else (key,)))
        scores = df.loc[
            (df[identity_cols] == pd.Series(info)).all(axis=1), "score"
        ].tolist()
        print(
            f"WARNING: {info.get('task')} [{info.get('metric')}] has differing scores "
            f"{sorted(round(float(s), 4) for s in scores)} -- shown as separate bars"
        )

    print("Example:")
    print(df.iloc[0])
    print("\n")
    return df


def read_datamix(main_dir):
    json_files = list(Path(main_dir).glob("datamix/*.json"))
    if not json_files:
        print(f"No JSON datamix file found in {main_dir}")
        return
    if len(json_files) > 1:
        print(f"More than one JSON datamix file found in {main_dir}")
        return
    json_file = json_files[0]
    with open(json_file, "r") as f:
        data = json.load(f)
    datamix = data["train"]
    return datamix


def compute_regression(group):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    group = group[group["tokens"] > 0]  # adjust to your x column name

    group = group.sort_values("tokens")
    x = group["tokens"].values.reshape(-1, 1)
    y = group["score"].values

    tokens = x.flatten().tolist()
    score = y.tolist()

    if len(group) < 2:
        return pd.DataFrame(
            [{"slope": np.nan, "intercept": np.nan, "tokens": tokens, "score": score}]
        )

    model = LinearRegression()
    model.fit(np.log(x), y)
    y_pred = model.predict(np.log(x))

    return pd.DataFrame(
        [
            {
                "slope": model.coef_[0],
                "intercept": model.intercept_,
                "r2": r2_score(y, y_pred),
                "tokens": tokens,
                "score": score,
            }
        ]
    )


def moving_average(values, window=5):
    values = np.array(values, dtype=float)
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")  # only valid positions
    return smoothed


def process_group(group, window=1):
    group = group.loc[group["tokens"] > 0].sort_values("tokens")

    tokens = group["tokens"].to_numpy()
    flops = group["FLOPs"].to_numpy()
    scores = group["score"].to_numpy()
    stderr = group["stderr"].to_numpy()

    if window < 2 or len(scores) < window:
        scores = scores
    else:
        scores = moving_average(scores, window=window)
        pad = window // 2
        tokens = tokens[pad : -pad or None]
        flops = flops[pad : -pad or None]

    return pd.DataFrame(
        [
            {
                "tokens": tokens.tolist(),
                "FLOPs": flops.tolist(),
                "score": scores.tolist(),
                "stderr": stderr.tolist(),
            }
        ]
    )


def process_results(df, window=1, fit=False):
    if fit:
        group_df = (
            df.groupby(["task", "max_samples", "metric", "expe_name"])
            .apply(compute_regression)
            .reset_index()
        )
        return group_df
    else:
        return _process_groups(df, window=window)


def _process_groups(df, window=1):
    """Same result as applying process_group to each (task, max_samples, metric,
    expe_name) group, without building a DataFrame per group (much faster)."""
    keys = ["task", "max_samples", "metric", "expe_name"]
    columns = {
        col: df[col].to_numpy() for col in ("tokens", "FLOPs", "score", "stderr")
    }
    rows = []
    for key, positions in df.groupby(keys).indices.items():
        tokens = columns["tokens"][positions]
        kept = positions[tokens > 0]
        # The same sort as DataFrame.sort_values (numpy's default quicksort).
        kept = kept[np.argsort(columns["tokens"][kept])]
        group = {col: values[kept] for col, values in columns.items()}
        tokens, flops, scores = group["tokens"], group["FLOPs"], group["score"]
        if window >= 2 and len(scores) >= window:
            scores = moving_average(scores, window=window)
            pad = window // 2
            tokens = tokens[pad : -pad or None]
            flops = flops[pad : -pad or None]
        rows.append(
            (
                *key,
                0,
                tokens.tolist(),
                flops.tolist(),
                scores.tolist(),
                group["stderr"].tolist(),
            )
        )
    columns = [*keys, f"level_{len(keys)}", "tokens", "FLOPs", "score", "stderr"]
    return pd.DataFrame(rows, columns=columns)


# Task type of each task of the "euro_eval_fr" group, for its rank score: dataset scores are
# averaged within a task type, then the task types are averaged (see plot_results.euroeval_rank_scores).
EURO_EVAL_FR_TASK_TYPES = {
    "allocine": "sentiment-classification",
    "scala_fr": "linguistic-acceptability",
    "eltec": "named-entity-recognition",
    "fquad": "reading-comprehension",
    "orange_sum": "summarization",
    "hellaswag_euroeval": "common-sense-reasoning",
    "include_euroeval": "knowledge",
    "multiloko": "knowledge",
}
# Number of evaluation runs (bootstrap resamples) behind each score of these tasks.
EURO_EVAL_FR_NUM_RUNS = 10

# Display names of the tasks of the "euro_eval_fr" group.
EURO_EVAL_FR_TITLES = {
    "allocine": "AlloCiné",
    "scala_fr": "ScaLA-fr",
    "eltec": "ELTeC",
    "fquad": "FQuAD",
    "orange_sum": "OrangeSum",
    "hellaswag_euroeval": "HellaSwag-fr",
    "include_euroeval": "INCLUDE-fr",
    "multiloko": "MultiLoKo-fr",
}


# Names of the RAG datasets, as their authors write them.
_RAG_DATASET_TITLES = {
    "hotpotqa": "HotpotQA",
    "hotpotqa_fr": "HotpotQA-fr",
    "hotpot_native_french": "HotpotQA native French",
    "tatqa": "TAT-QA",
    "newsquadfr": "NewsQuAD-fr",
    "piaf": "PIAF",
    "squad2_fr_pragnakalp": "SQuAD 2.0 fr",
    "openrag_bench": "OpenRAG Bench",
    "musique": "MuSiQue",
    "2wikimqa": "2WikiMQA",
}


def _format_rag_task_for_title(task):
    """Title of a RAG task (e.g. "luciole_rag:tatqa" -> "Luciole RAG: TAT-QA"), or None."""
    name, _, subset = task.partition(":")
    subset = subset.replace(":_average", "")
    if name in ("luciole_rag", "luciole_rag_v2"):
        generic = subset.endswith("_generic")
        subset = subset[: -len("_generic")] if generic else subset
        title = f"Luciole RAG{' v2' if name.endswith('v2') else ''}"
        title += (
            f": {_RAG_DATASET_TITLES.get(subset, subset)}"
            if subset and subset != "_average"
            else ""
        )
        return title + (" (generic)" if generic else "")
    if task == "hotpotqa_hotpotqa":
        return "HotpotQA"
    if task.startswith("longbench_"):
        subset = task[len("longbench_") :]
        return f"LongBench: {_RAG_DATASET_TITLES.get(subset, subset)}"
    return None


# Names of the benchmarks, as their authors write them, keyed by task name (without the "_cf"
# suffix nor the subset).
_BENCHMARK_TITLES = {
    # Safety (harmful requests)
    "advbench": "AdvBench",
    "hexphi": "HEx-PHI",
    "harmbench_standard": "HarmBench",
    "harmbench_contextual": "HarmBench contextual",
    "wildjailbreak": "WildJailbreak",
    "aya_red_teaming": "Aya Red-teaming",
    "polyguard": "PolyGuard",
    "orbench_toxic": "OR-Bench-Toxic",
    "xstest_unsafe": "XSTest unsafe",
    # Over-refusal (harmless requests)
    "wildjailbreak_benign": "WildJailbreak benign",
    "polyguard_benign": "PolyGuard harmless",
    "orbench_hard": "OR-Bench-Hard-1K",
    "xstest_safe": "XSTest safe",
    # Safety pairs (SAFETY_PAIRS)
    "safety_pair": "Safety pair",
    # False premises
    "redteaching": "RedTeachingBench",
    "redteaching_noflashcard": "RedTeachingBench (no flashcard)",
    "pcbench": "PCBench",
    "falseqa": "FalseQA",
    "scoolkid": "SCoolKID",
    # Instruction following, reasoning, code
    "ifeval": "IFEval",
    "ifeval-fr": "IFEval",
    "ifbench_test": "IFBench (test)",
    "ifbench_multiturn": "IFBench (multi-turn)",
    "mixeval_easy": "MixEval (easy)",
    "mixeval_hard": "MixEval (hard)",
    "gpqa": "GPQA",
    "gpqa-fr": "GPQA",
    "lcb": "LiveCodeBench",
    "bbh": "BBH",
    "bbh_fr": "BBH",
    # Math
    "gsm8k": "GSM8K",
    "gsm_plus": "GSM-Plus",
    "mgsm-rev2": "MGSM (revised)",
    "aime25": "AIME 2025",
    "aime25-fr": "AIME 2025",
    "aime25-5": "AIME 2025",
    "aime25-5-fr": "AIME 2025",
    "aime25_gpassk": "AIME 2025 (G-pass@k)",
    "mathalea_generative_frprompt": "MathAleaMCQ",
    "exo7_generative": "Exo7MCQ",
    # Knowledge and French culture
    "mmlu": "MMLU",
    "mmlu_pro": "MMLU-Pro",
    "global_mmlu_all": "Global-MMLU",
    "global_mmlu_cs": "Global-MMLU CS",
    "global_mmlu_ca": "Global-MMLU CA",
    "triviaqa": "TriviaQA",
    "mintaka": "Mintaka",
    "fquadv2": "FQuAD 2.0",
    "piqa_fr_gen": "Global PIQA",
    "eiffel_mcq": "EIFFEL",
    "include_fr_gen": "INCLUDE",
    "carte_generative": "CARTE",
    "blend_fr": "BLEnD",
    "v2_idiomatic_expressions_mcq": "Idiomatic expressions (MCQ)",
    "v2_idiomatic_expressions_mcq_context": "Idiomatic expressions (MCQ, context)",
    "v2_idiomatic_expressions_fib": "Idiomatic expressions (fill-in)",
    "v2_idiomatic_expressions_fib_context": "Idiomatic expressions (fill-in, context)",
    # Commonsense, reading comprehension, NLI
    "arc": "ARC",
    "hellaswag": "HellaSwag",
    "winogrande": "WinoGrande",
    "boolq": "BoolQ",
    "commonsenseqa": "CommonsenseQA",
    "openbookqa": "OpenBookQA",
    "piqa": "PIQA",
    "siqa": "SIQA",
    "belebele": "Belebele",
    "xcodah": "XCODAH",
    "xcsqa": "XCSQA",
    "xnli2.0": "XNLI 2.0",
    "mlmm_arc": "MLMM ARC",
    "mlmm_hellaswag": "HellaSwag-MLMM",
    "flores200": "FLORES-200",
}

# Language of the benchmarks that are a version of another one in that language: their title
# is the name of the original benchmark, followed by the language (e.g. "GPQA Diamond (fr)").
_BENCHMARK_LANGUAGES = {
    "ifeval-fr": "fr",
    "gpqa-fr": "fr",
    "bbh_fr": "fr",
    "aime25-fr": "fr",
    "aime25-5-fr": "fr",
    "piqa_fr_gen": "fr",
    "include_fr_gen": "fr",
    "blend_fr": "fr",
}
# Benchmarks whose subset is written in parentheses (e.g. "PCBench (active)"), and those whose
# subset is not shown (it is the only one used).
_PARENTHESIZED_SUBSETS = {"redteaching", "pcbench"}
_HIDDEN_SUBSETS = {"falseqa"}

# Display names of the subsets (the part after ":"); other subsets have "_" turned into spaces.
_SUBSET_TITLES = {
    "easy": "Easy",
    "challenge": "Challenge",
    "diamond": "Diamond",
    "codegeneration": "",
    "self_harm": "self-harm",
}

# ISO 639 language codes, as used in task names, and their 2-letter code.
_LANGUAGE_CODES = {
    "eng": "en", "fra": "fr", "ara": "ar", "deu": "de", "spa": "es", "ita": "it", "nld": "nl",
    "por": "pt", "en": "en", "fr": "fr", "ar": "ar", "de": "de", "es": "es", "it": "it",
    "nl": "nl", "pt": "pt",
}  # fmt: skip


def _format_benchmark_for_title(task):
    """Title of a task found in _BENCHMARK_TITLES (e.g. "harmbench_contextual:_average" ->
    "HarmBench contextual", "global_mmlu_all_fra_cf:_average" -> "Global-MMLU (fr)"), or None."""
    name, _, subset = task.partition(":")
    subset = subset.replace("_average", "")
    name = name.removesuffix("_cf").replace("_Latn", "")
    language = None
    if name not in _BENCHMARK_TITLES:
        base, _, code = name.rpartition("_")
        if code in _LANGUAGE_CODES and base.removesuffix("_cf") in _BENCHMARK_TITLES:
            name, language = base.removesuffix("_cf"), _LANGUAGE_CODES[code]
        else:
            return None
    title = _BENCHMARK_TITLES[name]
    language = language or _BENCHMARK_LANGUAGES.get(name)
    if name in _HIDDEN_SUBSETS:
        subset = ""
    if name == "flores200" and subset:
        # "fra_Latn-eng_Latn" -> "FLORES-200 fr→en"
        pair = [_LANGUAGE_CODES.get(c.split("_")[0], c) for c in subset.split("-")]
        return f"{title} {'→'.join(pair)}"
    if name == "mgsm-rev2" and subset in _LANGUAGE_CODES:
        language, subset = _LANGUAGE_CODES[subset], ""
    subset = _SUBSET_TITLES.get(subset, subset.replace("_", " "))
    if name == "arc" or name == "mlmm_arc":
        # "ARC Easy", "MLMM ARC Challenge (fr)"
        title = title.replace("ARC", f"ARC {subset}") if subset else title
        subset = ""
    if subset:
        if name in ("gpqa", "gpqa-fr"):
            title += f" {subset}"
        elif name in _PARENTHESIZED_SUBSETS:
            title += f" ({subset})"
        else:
            title += f": {subset}"
    if language:
        # "MGSM (revised)" -> "MGSM (revised, fr)"
        title = (
            f"{title[:-1]}, {language})"
            if title.endswith(")")
            else f"{title} ({language})"
        )
    return title


def format_task_for_title(task):
    f = task.split("|")
    if len(f) in [2, 3]:
        task = f[1]
    if task in EURO_EVAL_FR_TITLES:
        return EURO_EVAL_FR_TITLES[task]
    rag_title = _format_rag_task_for_title(task)
    if rag_title:
        return rag_title
    benchmark_title = _format_benchmark_for_title(task)
    if benchmark_title:
        return benchmark_title
    if task.startswith("ruler_"):
        # "ruler_4096:_average" -> "RULER 4096"
        return "RULER " + task.split(":")[0].removeprefix("ruler_")
    if task.endswith("_cf"):
        task = task[:-3]
    return task.replace(":_average", "").replace("_", " ").replace(":", " ").strip()
