"""Convert OpenRAG Bench to the luciole_rag row schema.

Reads a split of ``OpenLLM-France/OpenRAG-Bench`` (private: needs a Hugging
Face token with access to the organization) and writes a parquet file whose
rows match what the builder (``build_luciole_rag_eval.py``) reads:

- ``id``: stable example identifier (kept as-is)
- ``query``: user question (``question``)
- ``retrieved_documents``: list[str], the retrieved context chunks (``contexts``
  ``text``, in order)
- ``titles``: list[str], aligned with ``retrieved_documents`` (``filename``,
  disambiguated when a file appears several times in a row)
- ``supporting_index``: list[int], zero-based indices of the evidence chunks
  (roles ``gold``, ``gold_alternative``, ``gold_equivalent``)
- ``answer``: expected answer (``answer`` when ``answerable``, empty otherwise)

Usage::

    python evaluation/luciole_rag_bench/convert_openrag_to_luciole.py \
        [--revision <commit>] [--split reranked_gold] [--output test.parquet]

``luciole_rag_v2:openrag_bench`` reads the output of the ``reranked_gold`` split,
published as ``luciole/test.parquet`` under the ``luciole`` config of
OpenRAG-Bench itself, so it keeps the benchmark's licenses and visibility.
``reranked_gold`` guarantees every evidence chunk a slot among the 10, so it
measures the model alone; ``reranked`` also measures retrieval.
"""

import argparse
from collections import Counter

import pandas as pd
from datasets import Dataset
from huggingface_hub import hf_hub_download


SOURCE_REPO = "OpenLLM-France/OpenRAG-Bench"
# Every evidence chunk, not only the minimal ``answer_positions``: luciole_rag
# drops the supporting chunks to build synthetic unanswerables, and an evidence
# chunk left behind would keep the question answerable.
SUPPORTING_ROLES = {"gold", "gold_alternative", "gold_equivalent"}
REQUIRED_ROLE = "gold"


def disambiguated_titles(filenames: list[str]) -> list[str]:
    """Return unique per-row titles from a list of filenames.

    When a filename repeats within the row, later occurrences get a `` [n]``
    suffix (2, 3, ...) so every chunk keeps a distinct, citable title.
    """
    titles: list[str] = []
    seen: Counter[str] = Counter()
    for filename in filenames:
        key = filename or ""
        count = seen[key]
        seen[key] += 1
        title = key if count == 0 else f"{key} [{count + 1}]"
        titles.append(title)
    return titles


def convert_row(row: dict) -> dict:
    contexts = list(row["contexts"]) if row["contexts"] is not None else []
    retrieved = [str(c["text"]) for c in contexts]
    titles = disambiguated_titles([str(c.get("filename") or "") for c in contexts])
    supporting = [
        i for i, c in enumerate(contexts) if c.get("role") in SUPPORTING_ROLES
    ]
    # The chunks the question was generated from; the other supporting roles
    # are alternative evidence that can stand in for them.
    required = [i for i, c in enumerate(contexts) if c.get("role") == REQUIRED_ROLE]
    # The task reads a row as unanswerable from its supporting chunks, not from
    # the answerable flag. An answerable row whose evidence was not retrieved
    # (possible in the "reranked" split) is rightly unanswerable from its
    # context; an unanswerable row with supporting chunks would be scored
    # against an empty answer.
    if supporting and not row["answerable"]:
        raise ValueError(
            f"Row {row['id']!r}: answerable=False but {len(supporting)} supporting chunk(s)"
        )

    return {
        "id": row["id"],
        "query": row["question"],
        "retrieved_documents": retrieved,
        "titles": titles,
        "supporting_index": supporting,
        "required_index": required,
        "answer": (row["answer"] if row["answerable"] else ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--revision",
        default=None,
        help=f"Commit of {SOURCE_REPO} to convert (default: main).",
    )
    parser.add_argument(
        "--split", default="reranked_gold", choices=["reranked_gold", "reranked"]
    )
    parser.add_argument("--output", default="test.parquet", help="Output parquet file.")
    args = parser.parse_args()

    path = hf_hub_download(
        SOURCE_REPO,
        f"data/{args.split}.parquet",
        repo_type="dataset",
        revision=args.revision,
    )
    df = pd.read_parquet(path)
    rows = [convert_row(r) for r in df.to_dict(orient="records")]

    Dataset.from_list(rows).to_parquet(args.output)
    print(f"Converted {len(rows)} rows of {SOURCE_REPO}:{args.split} -> {args.output}")


if __name__ == "__main__":
    main()
