"""Write ``hotpotqa_audited_ids.txt``, the hotpotqa rows build_luciole_rag_eval.py keeps.

The hotpotqa source split (HotpotQA distractor validation, ``hotpotqa`` config of
OpenLLM-France/Luciole_RAG_unformatted at the revision the builder pins) is the
development set audited in "Do Not Blame Your RAG System" (ICLR 2027
submission). Its release gives an LLM Auditor verdict per question
(``data/audit_records/hotpotqa.csv``) and the labels of two human annotators on
a reviewed sample (``data/human_records/round*/p*.jsonl``). About a third of the
questions carry a defect (missing evidence, ambiguous question, wrong or
incomplete gold answer, mislabelled gold chunks), which turns a correct refusal
into a false refusal or a correct answer into a miss.

A question is sound when both annotators labelled it clean, or, short of two
human labels, when the Auditor found no error and no annotator flagged it.
Every other question is left out, as are the 30 the Auditor gave no usable
output for.

lighteval shuffles the rows with ``random.Random(42)`` and keeps the first N.
The ids are ordered so that this shuffle gives, on the new split:

- at ranks 0 to ``--protect`` - 1 (1,000), the sound questions of the former
  split at their former rank, each flagged one replaced at its rank by a sound
  question of the same type (bridge or comparison) taken further down;
- at ranks 0 to ``--human-n`` - 1 (500), only questions clean for two
  annotators (other questions there move further down);
- then every other sound question, in its former shuffled order.

    python select_hotpotqa_audited.py VALIDATION_JSONL AUDIT_CSV HUMAN_DIR \\
        [--output hotpotqa_audited_ids.txt]

VALIDATION_JSONL: ``hotpotqa/validation.jsonl`` of the pinned source revision;
AUDIT_CSV and HUMAN_DIR: ``data/audit_records/hotpotqa.csv`` and
``data/human_records`` of the paper's release, restored with its
``data/restore.py``.
"""

import argparse
import collections
import csv
import glob
import json
import random
from pathlib import Path

TYPES = ("bridge", "comparison")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("validation", type=Path)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("human_dir", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("hotpotqa_audited_ids.txt")
    )
    parser.add_argument("--protect", type=int, default=1000)
    parser.add_argument("--human-n", type=int, default=500)
    args = parser.parse_args()

    csv.field_size_limit(10**9)
    rows = [json.loads(line) for line in args.validation.open()]
    audit = {r["id"]: r for r in csv.DictReader(args.audit_csv.open())}
    human = collections.defaultdict(list)
    for path in sorted(glob.glob(f"{args.human_dir}/round*/p*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r["dataset"] == "hotpotqa":
                human[r["id"]].append(r["final_label"])

    def status(row_id: str) -> str:
        labels = human.get(row_id, [])
        if len(labels) >= 2 and all(label == "clean" for label in labels):
            return "clean_human"
        if any(label != "clean" for label in labels) or row_id not in audit:
            return "flagged"
        return "clean_audit" if audit[row_id]["error_category"] == "no_error" else "flagged"

    state = {r["id"]: status(r["id"]) for r in rows}
    kind = {
        r["id"]: "comparison"
        if r["id"] in audit and audit[r["id"]]["type"] == "comparison"
        else "bridge"
        for r in rows
    }
    order = list(rows)
    random.Random(42).shuffle(order)  # lighteval's order of the former split
    head, tail = order[: args.protect], order[args.protect :]

    # Replacements come from the tail, human-reviewed first, in shuffled order.
    pool = {
        t: [r for s in ("clean_human", "clean_audit") for r in tail if state[r["id"]] == s and kind[r["id"]] == t]
        for t in TYPES
    }
    used, target, moved = set(), [], []
    for rank, row in enumerate(head):
        keep = state[row["id"]] == "clean_human" if rank < args.human_n else state[row["id"]] != "flagged"
        if keep:
            target.append(row)
            continue
        if state[row["id"]] != "flagged":
            moved.append(row)  # sound for the Auditor alone: goes further down
        candidates = [
            r for r in pool[kind[row["id"]]] if rank >= args.human_n or state[r["id"]] == "clean_human"
        ]
        if not candidates:
            raise SystemExit(f"no {kind[row['id']]} replacement left at rank {rank}")
        pool[kind[row["id"]]].remove(candidates[0])
        used.add(candidates[0]["id"])
        target.append(candidates[0])
    target += [r for r in tail if state[r["id"]] != "flagged" and r["id"] not in used]
    target += moved

    # Place the rows so that lighteval's shuffle of the new split gives ``target``.
    places = list(range(len(target)))
    random.Random(42).shuffle(places)
    out = [None] * len(target)
    for k, place in enumerate(places):
        out[place] = target[k]
    check = list(out)
    random.Random(42).shuffle(check)
    assert [r["id"] for r in check] == [r["id"] for r in target]
    assert all(state[r["id"]] == "clean_human" for r in check[: args.human_n])

    args.output.write_text("".join(f"{r['id']}\n" for r in out))
    print(
        f"{args.output}: {len(out)} of {len(rows)} rows; "
        f"{dict(collections.Counter(state.values()))}; "
        f"{sum(a['id'] == b['id'] for a, b in zip(check[: args.human_n], head))} "
        f"of the first {args.human_n} unchanged"
    )


if __name__ == "__main__":
    main()
