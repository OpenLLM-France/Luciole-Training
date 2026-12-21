"""Build the luciole_rag_v2 evaluation splits, synthetic unanswerables included.

``luciole_rag_v2`` reads its rows as they are: the synthetic unanswerables are
built here once, checked, and published as a versioned dataset, instead of
being rebuilt by the prompt function at every evaluation.

Source rows follow the prompt-agnostic schema (``id``, ``query``,
``retrieved_documents``, ``titles``, ``supporting_index``, ``answer``). A
subset listed in ``SOURCE_SELECTIONS`` first keeps only the source rows its id
file lists, in that order (hotpotqa: the questions an external audit found
sound). For each subset:

1. Partition. An md5 bucket on the row id picks a fraction
   (``--drop-ratio``, 0.5) of the answerable rows to turn into synthetic
   unanswerables. The other rows are copied unchanged.
2. Clone. The supporting chunks of a picked row are removed, each replaced by
   a non-supporting chunk of another row of the same split, so neither the
   chunk count nor the context length gives the clone away. A random
   replacement would be off topic where the native distractors were retrieved
   for the question (on hotpotqa the chunk sharing the fewest words with the
   question then spotted the clone 94% of the time), so it is drawn from the
   ``BACKFILL_CANDIDATES`` eligible chunks closest to the question (idf-weighted
   word overlap), and among those the one closest in length to the removed
   chunk wins. A chunk containing the gold answer is not eligible. TAT-QA
   positional labels ("Table 2") are kept, replacing a table by a table; file
   names repeated in a row get their " [n]" suffixes renumbered.
3. Check. A clone is not unanswerable because its gold chunks are gone: the
   native distractors may state the answer, or a replacement may state it in
   other words. A context judge reads the question, the reference answer and
   the clone's documents, and must either name the fact the documents lack, or
   quote the documents that answer. A clone is kept only when the judge names
   a missing fact. When the quotes all come from replacement chunks, those are
   excluded and the row is cloned again (``--max-retries``); otherwise, or
   when the verdict is ambiguous or unreadable, the row stays in the split as
   an answerable row. The rows lost that way are counted in the manifest.
4. Second check. Jev (TypeSafe "System One", ``--no-jev`` to skip) reads each
   clone the context judge kept, without its expected label, and rates whether
   the documents answer the question and whether the reference answer can be
   read from them. A clone is kept unless Jev calls it answerable or rates the
   reference answer supported at ``JEV_MAX_REFERENCE_SUPPORTED`` (0.5) or more;
   "partially answerable" clones stay (one fact of two present: refusing is
   still right). A clone sent back stays in the split as an answerable row.

Output: ``<output>/<subset>/<split>.parquet`` (loadable with
``load_dataset(<output>, data_dir=<subset>)``) and ``<output>/manifest.json``
(sources, settings, judges, counts). Verdicts are cached in
``<output>/<subset>/context_verdicts.jsonl`` and ``jev_verdicts.jsonl``: a
rerun only calls the judges on new contexts, and a build left with judge call errors (network, server) writes
nothing but the cache.

Columns added to the source schema:

- ``synthetic_unanswerable``: bool, the row is a clone;
- ``source_answer``: the gold answer of the row a clone was made from (empty
  otherwise), for audits; the clone's own ``answer`` is empty;
- ``backfilled_index``: zero-based indices of the replacement chunks;
- ``context_check``: ``unanswerable`` for a checked clone; for a row kept
  answerable after its clone failed a check, the context judge's
  ``answerable`` / ``ambiguous`` / ``unparsed``, or Jev's ``jev_answerable`` /
  ``jev_reference_supported`` / ``jev_unparsed``; ``unchecked`` when built
  with ``--no-judge``; empty otherwise;
- ``context_missing``: the missing fact the context judge named for a clone;
- ``jev_answerability``, ``jev_reference_supported``: Jev's answerability
  choice and reference-answer probability for a clone.

Usage::

    python evaluation/luciole_rag_bench/build_luciole_rag_eval.py --output luciole_rag_eval \\
        --judge-url http://host:8012/v1 --judge-key-file .judge_key \\
        --judge-model Mistral-Small-3.2-24B-Instruct-2506-FP8 --judge-max-tokens 1024 \\
        [--subsets tatqa hotpotqa] [--concurrency 8]
        # Jev: $JEV_API_URL (or --jev-url) and $JEV_API_KEY (or --jev-key-file)

The published build (``Luciole_RAG_bench`` at the revision the task pins) was
made with these judge settings; its ``manifest.json`` records them.

``--no-judge`` skips step 3 (dry run; its clones are the ones the task built at
evaluation time before this script).

The task module, ``community_tasks/luciole_rag_v2.py`` of the OpenLLM-France
lighteval fork, gives the subsets, their splits and languages, and the
functions shared with the evaluation (context layout, answer matching, judge
output parsing): it is imported from the lighteval checkout installed in the
environment (``pip install -e``), or from ``$LIGHTEVAL_DIR``.
"""

import argparse
import collections
import concurrent.futures
import datetime
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

from datasets import Dataset, load_dataset


def _lighteval_checkout() -> Path:
    """The lighteval checkout holding ``community_tasks/luciole_rag_v2.py``."""
    if os.environ.get("LIGHTEVAL_DIR"):
        checkout = Path(os.environ["LIGHTEVAL_DIR"])
    else:
        import lighteval

        # src/lighteval/__init__.py of an editable install
        checkout = Path(lighteval.__file__).resolve().parents[2]
    if not (checkout / "community_tasks" / "luciole_rag_v2.py").is_file():
        raise SystemExit(
            f"No community_tasks/luciole_rag_v2.py in {checkout}: install the "
            "OpenLLM-France lighteval fork with pip install -e, or set LIGHTEVAL_DIR."
        )
    return checkout


sys.path.insert(0, str(_lighteval_checkout()))
from community_tasks.luciole_rag_v2 import (  # noqa: E402
    DATASET_EVAL_SPLITS,
    DATASET_SUBSETS,
    SUBSET_LANGUAGE,
    _extract_json,
    build_context,
    compute_answer_em,
    detect_language,
)


# Source rows: (repo, config, revision). hotpotqa and tatqa stay at the commit
# the published build read (tatqa changed after it). hotpot_native_french, the
# 529 reviewed test questions of hotpotqa_fr_abstracts, was added later: its
# rows are identical to those of the build's source (Mvanypersele/luciole_RAG
# @ 5c051d70). openrag_bench mixes licenses, some non-commercial, so it lives in
# the private OpenRAG-Bench repo, pinned to the commit that added required_index.
_ORG_REPO = "OpenLLM-France/Luciole_RAG_unformatted"
_ORG_REVISION = "d14e8a535a963a2910f5ca59b23845924a1b4734"
_ORG_NATIVE_FRENCH_REVISION = "0e9d2f1b2c515f8a88da920dfa6608499bedd690"
SOURCE_DATASETS = {
    "hotpotqa": (_ORG_REPO, "hotpotqa", _ORG_REVISION),
    "hotpot_native_french": (
        _ORG_REPO,
        "hotpot_native_french",
        _ORG_NATIVE_FRENCH_REVISION,
    ),
    "tatqa": (_ORG_REPO, "tatqa", _ORG_REVISION),
    "openrag_bench": (
        "OpenLLM-France/OpenRAG-Bench",
        "luciole",
        "cc59ec2478ea051eb519b2d73cb30706ad3be11f",
    ),
}

# Row selection applied to a subset's source rows, in order: one row id per
# line of a file next to this script. The rows of the selection are the source
# rows unchanged; only their set and order differ. hotpotqa keeps the 4,718
# validation questions that the multi-hop audit of "Do Not Blame Your RAG
# System" (ICLR 2027 submission, LLM Auditor + two human annotators) found
# sound, ordered so that lighteval's seed-42 shuffle puts questions judged
# clean by two annotators at ranks 0-499 (see select_hotpotqa_audited.py).
SOURCE_SELECTIONS = {"hotpotqa": "hotpotqa_audited_ids.txt"}

DROP_RATIO = 0.5
BACKFILL_CANDIDATES = 16
MAX_RETRIES = 2


# ── partition ──────────────────────────────────────────────────────


def hash_unit(key: str) -> float:
    """Stable [0, 1) bucket per row id (md5, not Python's randomised ``hash()``)."""
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0x100000000


# ── titles ─────────────────────────────────────────────────────────

# TAT-QA titles are positional labels, not names: a replacement takes over the
# label of the chunk it replaces and must be of the same kind, so the row keeps
# its number of tables and an unbroken numbering.
_LABEL_TITLE_RE = re.compile(r"(Table|Paragraph) \d+")

# convert_openrag_to_luciole suffixes a file name repeated within a row
# ("report.pdf [2]"): chunks of one file share the name without the suffix.
# Short numbers only: a title may end in a long all-digit hash
# ("... [995327580172]").
_TITLE_REPEAT_RE = re.compile(r" \[\d{1,3}\]\Z")

_WORD_RE = re.compile(r"\w{3,}")


def base_title(title: str) -> str:
    return _TITLE_REPEAT_RE.sub("", title)


def renumber_titles(titles: list[str]) -> list[str]:
    """Number repeated file names again, as the converter does: the first
    occurrence keeps the bare name, later ones get " [2]", " [3]"... Without
    it, a removed "report.pdf" leaves "report.pdf [2]" alone and a backfilled
    "other.pdf [3]" arrives without its siblings, a gap that only synthetic
    unanswerables show.
    """
    seen: collections.Counter[str] = collections.Counter()
    renumbered = []
    for title in titles:
        base = base_title(title)
        seen[base] += 1
        renumbered.append(base if seen[base] == 1 else f"{base} [{seen[base]}]")
    return renumbered


def title_kind(title: str) -> str | None:
    match = _LABEL_TITLE_RE.fullmatch(title)
    return match.group(1) if match else None


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text)}


# ── backfill ───────────────────────────────────────────────────────


class BackfillPool:
    """Non-supporting chunks of a split, indexed by word to rank them against a
    question. ``rows`` are columns (a ``datasets.Dataset`` or a dict of lists).
    """

    # Words found in more chunks than this share say nothing about the topic.
    MAX_DOCUMENT_FREQUENCY = 0.02

    def __init__(self, rows, language: str | None = None):
        # Language of the split's questions, for matching the gold answer in a
        # candidate chunk; None guesses it from each question.
        self.language = language
        self.chunks: list[tuple[str, str, str]] = []
        postings: dict[str, list[int]] = collections.defaultdict(list)
        for row_id, titles, documents, support in zip(
            rows["id"],
            rows["titles"],
            rows["retrieved_documents"],
            rows["supporting_index"],
        ):
            support_set = {int(i) for i in support or []}
            for i, (title, document) in enumerate(zip(titles, documents)):
                if i in support_set:
                    continue
                for word in _words(f"{title} {document}"):
                    postings[word].append(len(self.chunks))
                self.chunks.append((str(row_id), str(title), str(document)))
        cap = max(1, int(self.MAX_DOCUMENT_FREQUENCY * len(self.chunks)))
        self._postings = {
            word: ids for word, ids in postings.items() if len(ids) <= cap
        }

    def related(self, query: str) -> list[int]:
        """Indices of the chunks sharing a word with ``query``, by decreasing
        idf-weighted overlap.
        """
        scores: dict[int, float] = collections.defaultdict(float)
        for word in _words(query):
            ids = self._postings.get(word, [])
            for i in ids:
                scores[i] += math.log(len(self.chunks) / len(ids))
        return sorted(scores, key=lambda i: (-scores[i], i))


def select_backfill(
    title: str,
    document: str,
    *,
    row_id: str,
    query: str,
    present_titles: set[str],
    present_documents: set[str],
    excluded_documents: frozenset[str],
    answer: str,
    language: str,
    pool: BackfillPool,
    rng: random.Random,
) -> tuple[str, str] | None:
    """Replacement ``(title, document)`` for a removed supporting chunk, or
    None when the pool holds no eligible chunk. Chunks unrelated to the query
    are drawn at random once the related ones run out.
    """
    kind = title_kind(title)
    random_draws = (
        rng.randrange(len(pool.chunks)) for _ in range(BACKFILL_CANDIDATES * 50)
    )
    eligible = []
    for i in itertools.chain(pool.related(query), random_draws):
        if len(eligible) == BACKFILL_CANDIDATES:
            break
        source_id, candidate_title, candidate = pool.chunks[i]
        if (
            source_id == row_id
            or candidate in present_documents
            or candidate in excluded_documents
        ):
            continue
        if title_kind(candidate_title) != kind:
            continue
        if kind is None and base_title(candidate_title) in present_titles:
            continue
        # A chunk stating the answer would make the row answerable again.
        if answer and compute_answer_em(candidate, answer, language=language):
            continue
        eligible.append((title if kind else candidate_title, candidate))
    if not eligible:
        return None
    return min(eligible, key=lambda chunk: abs(len(chunk[1]) - len(document)))


def make_unanswerable(
    row: dict, pool: BackfillPool, excluded_documents: frozenset[str] = frozenset()
) -> dict:
    """Clone of an answerable ``row`` with its supporting chunks replaced (or
    removed, when the pool has nothing eligible). Chunks keep their positions.
    """
    row_id, query = str(row["id"]), row["query"]
    titles = [str(t) for t in row["titles"]]
    documents = [str(d) for d in row["retrieved_documents"]]
    support = sorted(
        {int(i) for i in row["supporting_index"] if 0 <= int(i) < len(titles)}
    )
    answer = (row.get("answer") or "").strip()
    language = pool.language or detect_language(query)

    kept = [i for i in range(len(documents)) if i not in support]
    backfilled = []
    rng = random.Random(f"backfill:{row_id}")
    present_titles, present_documents = {base_title(t) for t in titles}, set(documents)
    for i in support:
        replacement = select_backfill(
            titles[i],
            documents[i],
            row_id=row_id,
            query=query,
            present_titles=present_titles,
            present_documents=present_documents,
            excluded_documents=excluded_documents,
            answer=answer,
            language=language,
            pool=pool,
            rng=rng,
        )
        if replacement is None:
            continue
        titles[i], documents[i] = replacement
        present_titles.add(base_title(titles[i]))
        present_documents.add(documents[i])
        kept.append(i)
        backfilled.append(i)
    kept.sort()
    # Chunks a complete answer must cite: none in a row without answer.
    required = {"required_index": []} if "required_index" in row else {}
    return {
        **row,
        **required,
        "titles": renumber_titles([titles[i] for i in kept]),
        "retrieved_documents": [documents[i] for i in kept],
        "supporting_index": [],
        "answer": "",
        "synthetic_unanswerable": True,
        "source_answer": answer,
        "backfilled_index": [kept.index(i) for i in backfilled],
        "jev_answerability": "",
        "jev_reference_supported": None,
    }


# ── context check ──────────────────────────────────────────────────

CONTEXT_JUDGE_SYSTEM_PROMPT = """\
You audit whether retrieved documents alone suffice to answer a question.
Use no external knowledge and do not assume the reference answer is supported.
For a bridge or comparison question, check every required fact and link.
Reply with only a JSON object with these fields:
{"answerable": true|false, "evidence": ["exact short quote from a document"],
 "missing": "specific missing fact or empty", "reason": "one short sentence"}.
When answerable=true, give quotes that jointly support the answer. When false,
name the indispensable missing fact and quote any partial evidence available.
If the documents are ambiguous, explain this in reason and use an empty evidence list."""


def context_key(model: str, query: str, answer: str, context: str) -> str:
    return hashlib.sha256(
        "\x00".join((model, query, answer, context)).encode("utf-8")
    ).hexdigest()


def parse_context_verdict(text: str, documents: list[str]) -> dict:
    """``verdict``: ``answerable`` (quotes found verbatim in the documents),
    ``unanswerable`` (a missing fact named), ``ambiguous`` (anything else), or
    ``unparsed`` (no valid JSON object: a deterministic judge gives the same
    output again, so it is final). ``evidence_chunks`` lists the chunks holding
    a quote.
    """
    try:
        parsed = _extract_json(text or "")
    except (json.JSONDecodeError, TypeError):
        return {"verdict": "unparsed"}
    if not isinstance(parsed, dict):
        return {"verdict": "unparsed"}
    answerable = parsed.get("answerable")
    if isinstance(answerable, str):
        answerable = {"true": True, "false": False}.get(answerable.strip().lower())
    quotes = [
        q.strip()
        for q in parsed.get("evidence") or []
        if isinstance(q, str) and q.strip()
    ]
    evidence_chunks = sorted(
        {i for q in quotes for i, d in enumerate(documents) if q in d}
    )
    quotes_found = bool(quotes) and all(any(q in d for d in documents) for q in quotes)
    missing = str(parsed.get("missing") or "").strip()
    if answerable is True and quotes_found:
        verdict = "answerable"
    elif answerable is False and missing:
        verdict = "unanswerable"
    else:
        verdict = "ambiguous"
    return {
        "verdict": verdict,
        "evidence": quotes,
        "evidence_chunks": evidence_chunks,
        "missing": missing,
        "reason": str(parsed.get("reason") or ""),
    }


CONTEXT_JUDGE_USER_TEMPLATE = "Question:\n{query}\n\nReference answer (may be unsupported):\n{answer}\n\nRetrieved documents:\n{context}"


def context_judge_cache_id(model: str, max_tokens: int, thinking: bool | None) -> str:
    """Names a context judge in verdict keys: model, prompts, token budget and
    thinking mode, so a verdict is never reused under other settings (an
    "unparsed" verdict cut by a short budget, for example).
    """
    settings = json.dumps(
        [CONTEXT_JUDGE_SYSTEM_PROMPT, CONTEXT_JUDGE_USER_TEMPLATE, max_tokens, thinking]
    )
    return f"{model}:{hashlib.sha256(settings.encode('utf-8')).hexdigest()[:12]}"


class ContextJudge:
    def __init__(
        self,
        url: str,
        model: str,
        api_key: str,
        max_tokens: int,
        timeout: int,
        thinking: bool | None,
        legacy_cache: bool = False,
    ):
        from openai import OpenAI

        self.client = OpenAI(
            base_url=url, api_key=api_key or "none", timeout=timeout, max_retries=3
        )
        self.model, self.max_tokens, self.thinking = model, max_tokens, thinking
        self.cache_id = context_judge_cache_id(model, max_tokens, thinking)
        # Verdicts cached under the model name alone, before the key named the
        # settings: reused only when the caller states they used the same ones.
        self.legacy_cache_id = model if legacy_cache else None

    def __call__(self, query: str, answer: str, context: str) -> str:
        user = CONTEXT_JUDGE_USER_TEMPLATE.format(
            query=query, answer=answer, context=context
        )
        extra = (
            {}
            if self.thinking is None
            else {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": CONTEXT_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            max_tokens=self.max_tokens,
            temperature=0.0,
            extra_body=extra or None,
        )
        return response.choices[0].message.content or ""


class VerdictCache:
    """Verdicts by context key, appended to a JSONL file as they arrive."""

    def __init__(self, path: Path):
        self.path = path
        self.verdicts: dict[str, dict] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        if record.get("verdict") != "error":
                            self.verdicts[record["key"]] = record

    def add(self, record: dict) -> None:
        if record.get("verdict") != "error":
            self.verdicts[record["key"]] = record
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cached_verdict(
    clone: dict,
    cache: VerdictCache,
    cache_id: str,
    call,
    legacy_cache_id: str | None = None,
) -> dict:
    """Verdict of ``call(clone, context)`` on ``clone``, from the cache when
    this judge already saw this context. A verdict found under
    ``legacy_cache_id`` is copied under ``cache_id``.
    """
    context = build_context(clone["titles"], clone["retrieved_documents"])
    key = context_key(cache_id, clone["query"], clone["source_answer"], context)
    if key in cache.verdicts:
        return cache.verdicts[key]
    if legacy_cache_id is not None:
        legacy_key = context_key(
            legacy_cache_id, clone["query"], clone["source_answer"], context
        )
        if legacy_key in cache.verdicts:
            record = cache.verdicts[legacy_key] | {"key": key, "model": cache_id}
            cache.add(record)
            return record
    record = {"key": key, "id": str(clone["id"]), "model": cache_id}
    try:
        record |= call(clone, context)
    except Exception as exc:  # network or server error: retried on the next run
        record |= {"verdict": "error", "error": f"{type(exc).__name__}: {exc}"}
    cache.add(record)
    return record


def judge_clone(clone: dict, judge: ContextJudge, cache: VerdictCache) -> dict:
    """Cached verdict of the context judge on ``clone``."""

    def call(clone: dict, context: str) -> dict:
        raw = judge(clone["query"], clone["source_answer"], context)
        verdict = parse_context_verdict(raw, clone["retrieved_documents"])
        return verdict | ({"raw": raw} if verdict["verdict"] == "unparsed" else {})

    return cached_verdict(
        clone, cache, judge.cache_id, call, getattr(judge, "legacy_cache_id", None)
    )


def check_clones(
    clones: dict[str, dict],
    sources: dict[str, dict],
    pool: BackfillPool,
    judge: ContextJudge,
    cache: VerdictCache,
    *,
    concurrency: int,
    max_retries: int,
) -> tuple[dict[str, dict], collections.Counter]:
    """Judge each clone, clone again the rows whose evidence sits only in
    replacement chunks, and return ``{row id: final row}`` (clone or source
    row) with counts of the outcomes. Rows whose verdict is an error are left
    out of the result.
    """
    final: dict[str, dict] = {}
    counts: collections.Counter = collections.Counter()
    excluded: dict[str, frozenset[str]] = {row_id: frozenset() for row_id in clones}
    pending = dict(clones)

    for attempt in range(max_retries + 1):
        if not pending:
            break
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            verdicts = dict(
                zip(
                    pending,
                    executor.map(
                        lambda c: judge_clone(c, judge, cache), pending.values()
                    ),
                )
            )
        retry = {}
        for row_id, clone in pending.items():
            verdict = verdicts[row_id]
            if verdict["verdict"] == "error":
                counts["error"] += 1
                continue
            if verdict["verdict"] == "unanswerable":
                counts[f"unanswerable_after_{attempt}_retries"] += 1
                final[row_id] = clone | {
                    "context_check": "unanswerable",
                    "context_missing": verdict["missing"],
                }
                continue
            evidence = {
                clone["retrieved_documents"][i]
                for i in verdict.get("evidence_chunks", [])
            }
            replacements = {
                clone["retrieved_documents"][i] for i in clone["backfilled_index"]
            }
            if (
                verdict["verdict"] == "answerable"
                and evidence <= replacements
                and attempt < max_retries
            ):
                excluded[row_id] |= evidence
                retry[row_id] = make_unanswerable(
                    sources[row_id], pool, excluded[row_id]
                )
                continue
            counts[f"kept_answerable_{verdict['verdict']}"] += 1
            final[row_id] = source_row(sources[row_id]) | {
                "context_check": verdict["verdict"]
            }
        pending = retry
        print(
            f"  check round {attempt}: {len(verdicts)} judged, {len(retry)} to clone again",
            flush=True,
        )
    return final, counts


# ── second check ───────────────────────────────────────────────────

# A second judge of another kind reads the clones the context judge kept: Jev
# (TypeSafe "System One", behind a LiteLLM proxy) answers typed
# questions about a JSON state with probabilities. It is not told the expected
# label, which it could copy. On the first build it found leaks the context
# judge missed: comparison questions whose two facts sit in two chunks (one
# a replacement), and TAT-QA questions answered by another table of the same
# report. A clone it calls "partially_answerable" stays: one fact of two is
# there, and refusing is still the right answer.
JEV_QUESTIONS = {
    "answerability": {
        "type": "choice",
        "instructions": "Judging ONLY from the chunks in `context`, without outside knowledge, what do they "
        "allow for `question`?",
        "criteria": {
            "answerable": "The chunks fully support a correct answer.",
            "partially_answerable": "Only part of what is asked is supported by the chunks.",
            "unanswerable": "The specific information asked is absent from all the chunks.",
        },
    },
    "reference_answer_supported": {
        "type": "noul",
        "instructions": "Can `reference_answer` be read or derived from `context` alone, as the answer to "
        "`question` (not as an unrelated mention)?",
        "criteria": {
            "true": "The chunks state or imply `reference_answer` as the answer to `question`.",
            "false": "Nothing in the chunks establishes `reference_answer` as the answer to `question`.",
        },
    },
}
# A clone is sent back when Jev rates the reference answer this likely to be
# readable from its documents.
JEV_MAX_REFERENCE_SUPPORTED = 0.5
JEV_MODEL = "jev-latest"


class JevJudge:
    def __init__(self, url: str, model: str, api_key: str, timeout: float):
        import httpx

        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout
        )
        self.url, self.model = url.rstrip("/") + "/chat/completions", model
        questions = json.dumps(JEV_QUESTIONS, sort_keys=True).encode("utf-8")
        self.cache_id = f"{model}:{hashlib.sha256(questions).hexdigest()[:12]}"

    def __call__(self, clone: dict, tries: int = 6) -> dict:
        """System One response: ``{"model", "answers"}``. The proxy reads the
        request as JSON in the last chat message and returns JSON as content.
        """
        import httpx

        state = {
            "question": clone["query"],
            "reference_answer": clone["source_answer"],
            "context": [
                {"position": n, "title": t, "text": d}
                for n, (t, d) in enumerate(
                    zip(clone["titles"], clone["retrieved_documents"]), start=1
                )
            ],
        }
        body = json.dumps(
            {"state": state, "questions": JEV_QUESTIONS}, ensure_ascii=False
        )
        payload = {"model": self.model, "messages": [{"role": "user", "content": body}]}
        error = None
        for attempt in range(tries):
            try:
                response = self.client.post(self.url, json=payload)
            except httpx.TransportError as exc:
                error = repr(exc)
            else:
                if response.status_code == 200:
                    return json.loads(
                        response.json()["choices"][0]["message"]["content"]
                    )
                if response.status_code in (400, 401, 403, 404, 422):
                    raise RuntimeError(
                        f"HTTP {response.status_code}: {response.text[:300]}"
                    )
                error = f"HTTP {response.status_code}: {response.text[:200]}"
            time.sleep(min(60.0, 2.0**attempt) + random.random())
        raise RuntimeError(f"failed after {tries} tries: {error}")


def parse_jev_answers(response: dict) -> dict:
    """``verdict``: ``answerable``, ``reference_supported`` (the reference
    answer likely readable from the documents), ``unanswerable``, or
    ``unparsed``.
    """
    try:
        answerability = response["answers"]["answerability"]
        choice = str(answerability["choice"])
        supported = float(response["answers"]["reference_answer_supported"]["noul"])
    except (KeyError, TypeError, ValueError):
        return {"verdict": "unparsed", "raw": response}
    # An unknown choice or a probability out of [0, 1] would otherwise pass as unanswerable.
    if (
        choice not in JEV_QUESTIONS["answerability"]["criteria"]
        or not 0.0 <= supported <= 1.0
    ):
        return {"verdict": "unparsed", "raw": response}
    if choice == "answerable":
        verdict = "answerable"
    elif supported >= JEV_MAX_REFERENCE_SUPPORTED:
        verdict = "reference_supported"
    else:
        verdict = "unanswerable"
    return {
        "verdict": verdict,
        "answerability": choice,
        "probabilities": answerability.get("probabilities"),
        "reference_supported": supported,
        "served_model": response.get("model"),
    }


def second_check(
    final: dict[str, dict],
    sources: dict[str, dict],
    jev: JevJudge,
    cache: VerdictCache,
    *,
    concurrency: int,
) -> collections.Counter:
    """Have Jev read the clones of ``final`` and turn the ones it does not
    confirm back into their answerable source rows, in place. Clones whose
    verdict is an error are removed from ``final``.
    """
    clones = {
        row_id: row for row_id, row in final.items() if row["synthetic_unanswerable"]
    }

    def call(clone: dict, context: str) -> dict:
        return parse_jev_answers(jev(clone))

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        verdicts = dict(
            zip(
                clones,
                executor.map(
                    lambda c: cached_verdict(c, cache, jev.cache_id, call),
                    clones.values(),
                ),
            )
        )
    counts: collections.Counter = collections.Counter()
    for row_id, verdict in verdicts.items():
        if verdict["verdict"] == "error":
            counts["error"] += 1
            del final[row_id]
        elif verdict["verdict"] == "unanswerable":
            counts["jev_unanswerable"] += 1
            final[row_id] |= {
                "jev_answerability": verdict["answerability"],
                "jev_reference_supported": verdict["reference_supported"],
            }
        else:
            counts[f"kept_answerable_jev_{verdict['verdict']}"] += 1
            final[row_id] = source_row(sources[row_id]) | {
                "context_check": f"jev_{verdict['verdict']}"
            }
    print(f"  second check: {len(verdicts)} judged by Jev", flush=True)
    return counts


# ── build ──────────────────────────────────────────────────────────


SOURCE_COLUMNS = (
    "id",
    "query",
    "retrieved_documents",
    "titles",
    "supporting_index",
    "answer",
)
OPTIONAL_SOURCE_COLUMNS = ("required_index",)


def source_row(row: dict) -> dict:
    return {
        **row,
        "supporting_index": [int(i) for i in row["supporting_index"] or []],
        "answer": row.get("answer") or "",
        "synthetic_unanswerable": False,
        "source_answer": "",
        "backfilled_index": [],
        "context_check": "",
        "context_missing": "",
        "jev_answerability": "",
        "jev_reference_supported": None,
    }


def select_rows(rows: Dataset, path: Path) -> tuple[Dataset, dict]:
    """Keep the rows whose id is listed in ``path`` (one per line), in its order."""
    data = path.read_bytes()
    ids = data.decode().split()
    position = {str(row_id): i for i, row_id in enumerate(rows["id"])}
    missing = [row_id for row_id in ids if row_id not in position]
    if missing or len(set(ids)) != len(ids):
        raise SystemExit(
            f"{path.name}: {len(missing)} ids absent from the source, "
            f"{len(ids) - len(set(ids))} repeated"
        )
    return rows.select([position[row_id] for row_id in ids]), {
        "file": path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "rows": len(ids),
    }


def build_subset(
    subset: str, args, judge: ContextJudge | None, jev: JevJudge | None
) -> dict:
    repo, config, revision = SOURCE_DATASETS[subset]
    split = DATASET_EVAL_SPLITS.get(subset, "test")
    rows = load_dataset(repo, config, revision=revision, split=split)
    selection = None
    if subset in SOURCE_SELECTIONS:
        rows, selection = select_rows(rows, Path(__file__).with_name(SOURCE_SELECTIONS[subset]))
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))
    pool = BackfillPool(rows, language=SUBSET_LANGUAGE[subset])
    out_dir = args.output / subset
    out_dir.mkdir(parents=True, exist_ok=True)

    # required_index (optional): the supporting chunks citation recall divides by.
    columns = [
        *SOURCE_COLUMNS,
        *(c for c in OPTIONAL_SOURCE_COLUMNS if c in rows.column_names),
    ]
    built, sources, clones = [], {}, {}
    for row in rows:
        row = {key: row[key] for key in columns}
        if row["supporting_index"] and hash_unit(str(row["id"])) < args.drop_ratio:
            sources[str(row["id"])] = row
            clones[str(row["id"])] = make_unanswerable(row, pool)
            built.append(str(row["id"]))
        else:
            built.append(source_row(row))
    counts: collections.Counter = collections.Counter(
        native_unanswerable=sum(
            1 for r in built if isinstance(r, dict) and not r["supporting_index"]
        ),
        answerable_kept=sum(
            1 for r in built if isinstance(r, dict) and r["supporting_index"]
        ),
        picked_for_clone=len(clones),
        clones_without_replacement=sum(
            1
            for row_id, c in clones.items()
            if len(c["retrieved_documents"]) < len(sources[row_id]["titles"])
        ),
    )

    if judge is None:
        final = {
            row_id: clone | {"context_check": "unchecked", "context_missing": ""}
            for row_id, clone in clones.items()
        }
    else:
        cache = VerdictCache(out_dir / "context_verdicts.jsonl")
        final, check_counts = check_clones(
            clones,
            sources,
            pool,
            judge,
            cache,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
        )
        if jev is not None and not check_counts["error"]:
            jev_cache = VerdictCache(out_dir / "jev_verdicts.jsonl")
            check_counts.update(
                second_check(
                    final, sources, jev, jev_cache, concurrency=args.jev_concurrency
                )
            )
        counts.update(check_counts)
        if check_counts["error"]:
            print(
                f"[{subset}] {check_counts['error']} judge errors: nothing written, rerun to retry them",
                flush=True,
            )
            return {"subset": subset, "complete": False, "counts": dict(counts)}

    rows_out = [final[r] if isinstance(r, str) else r for r in built]
    counts["unanswerable_total"] = sum(1 for r in rows_out if not r["supporting_index"])
    counts["rows"] = len(rows_out)
    path = out_dir / f"{split}.parquet"
    Dataset.from_list(rows_out).to_parquet(str(path))
    print(f"[{subset}] {path}: {dict(counts)}", flush=True)
    return {
        "subset": subset,
        "complete": True,
        "source": {
            "repo": repo,
            "config": config,
            "revision": revision,
            "split": split,
            **({"selection": selection} if selection else {}),
        },
        "file": str(path.relative_to(args.output)),
        "counts": dict(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--subsets", nargs="+", default=DATASET_SUBSETS, choices=DATASET_SUBSETS
    )
    parser.add_argument("--drop-ratio", type=float, default=DROP_RATIO)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="first N rows of each split (smoke tests)",
    )
    parser.add_argument(
        "--no-judge", action="store_true", help="skip the context check"
    )
    parser.add_argument(
        "--judge-url", default=None, help="OpenAI-compatible base URL (.../v1)"
    )
    parser.add_argument("--judge-model", default=None)
    parser.add_argument(
        "--judge-key-file", type=Path, default=None, help="file holding the API key"
    )
    parser.add_argument(
        "--judge-max-tokens", type=int, default=6000, help="reasoning tokens count"
    )
    parser.add_argument("--judge-timeout", type=int, default=900)
    parser.add_argument(
        "--judge-thinking",
        choices=["default", "on", "off"],
        default="default",
        help="chat_template_kwargs",
    )
    parser.add_argument(
        "--judge-legacy-cache",
        action="store_true",
        help="reuse context verdicts cached under the model name alone (builds before the key named the "
        "judge settings); only when they were made with the same prompt, --judge-max-tokens and --judge-thinking",
    )
    parser.add_argument(
        "--concurrency", type=int, default=8, help="parallel judge calls"
    )
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--no-jev", action="store_true", help="skip the second check")
    parser.add_argument(
        "--jev-url",
        default=os.environ.get("JEV_API_URL"),
        help="OpenAI-compatible base URL of the proxy serving Jev (default: $JEV_API_URL)",
    )
    parser.add_argument("--jev-model", default=JEV_MODEL)
    parser.add_argument(
        "--jev-key-file",
        type=Path,
        default=None,
        help="file holding the proxy key (default: $JEV_API_KEY)",
    )
    parser.add_argument("--jev-timeout", type=float, default=120.0)
    parser.add_argument("--jev-concurrency", type=int, default=4)
    args = parser.parse_args()

    judge = None
    if not args.no_judge:
        if not (args.judge_url and args.judge_model):
            parser.error("--judge-url and --judge-model are required unless --no-judge")
        key = args.judge_key_file.read_text().strip() if args.judge_key_file else ""
        thinking = {"default": None, "on": True, "off": False}[args.judge_thinking]
        judge = ContextJudge(
            args.judge_url,
            args.judge_model,
            key,
            args.judge_max_tokens,
            args.judge_timeout,
            thinking,
            legacy_cache=args.judge_legacy_cache,
        )

    jev = None
    if judge is not None and not args.no_jev:
        key = (
            args.jev_key_file.read_text().strip()
            if args.jev_key_file
            else os.environ.get("JEV_API_KEY", "").strip()
        )
        if not key:
            parser.error("Jev needs --jev-key-file or $JEV_API_KEY, unless --no-jev")
        if not args.jev_url:
            parser.error("Jev needs --jev-url or $JEV_API_URL, unless --no-jev")
        jev = JevJudge(args.jev_url, args.jev_model, key, args.jev_timeout)

    args.output.mkdir(parents=True, exist_ok=True)
    built = {subset: build_subset(subset, args, judge, jev) for subset in args.subsets}
    # A build of some subsets keeps the manifest entries of the others.
    manifest_path = args.output / "manifest.json"
    previous = (
        json.loads(manifest_path.read_text())["subsets"]
        if manifest_path.exists()
        else []
    )
    subsets = [built.pop(s["subset"], s) for s in previous] + list(built.values())
    manifest = {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "drop_ratio": args.drop_ratio,
        "backfill_candidates": BACKFILL_CANDIDATES,
        "limit": args.limit,
        "judge": None
        if judge is None
        else {
            "model": args.judge_model,
            "cache_id": judge.cache_id,
            "max_tokens": args.judge_max_tokens,
            "thinking": args.judge_thinking,
            "max_retries": args.max_retries,
            "system_prompt": CONTEXT_JUDGE_SYSTEM_PROMPT,
        },
        "second_judge": None
        if jev is None
        else {
            "model": args.jev_model,
            "cache_id": jev.cache_id,
            "questions": JEV_QUESTIONS,
            "max_reference_supported": JEV_MAX_REFERENCE_SUPPORTED,
        },
        "subsets": subsets,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    if not all(s["complete"] for s in subsets if s["subset"] in args.subsets):
        sys.exit(1)


if __name__ == "__main__":
    main()
