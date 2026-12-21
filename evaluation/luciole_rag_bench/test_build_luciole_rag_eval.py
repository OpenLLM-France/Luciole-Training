import json

import build_luciole_rag_eval as build


QUERY = "Where was Ada Lovelace born?"


def _rag_rows(*rows):
    """Columns of rows given as ``(id, titles, documents, supporting_index, answer)``."""
    keys = ("id", "titles", "retrieved_documents", "supporting_index", "answer")
    return {key: [row[k] for row in rows] for k, key in enumerate(keys)}


def _row(columns, i):
    return {key: values[i] for key, values in columns.items()} | {"query": QUERY}


def _clone(rows, i=0, excluded=frozenset()):
    return build.make_unanswerable(_row(rows, i), build.BackfillPool(rows), excluded)


def test_removed_supports_are_replaced_one_for_one():
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron", "Babbage"], ["Ada was born in London.", "b", "c"], [0], "London"),
        ("q2", ["Ada Lovelace (play)", "Paris"], ["A play about Ada Lovelace's life.", "London is large."], [], ""),
    )
    clone = _clone(rows)
    # The chunk about the play shares the question's words; the one stating
    # the answer is rejected.
    assert clone["titles"] == ["Ada Lovelace (play)", "Byron", "Babbage"]
    assert clone["backfilled_index"] == [0]
    assert clone["supporting_index"] == [] and clone["answer"] == ""
    assert clone["source_answer"] == "London" and clone["synthetic_unanswerable"]


def test_removed_supports_are_dropped_when_nothing_is_eligible():
    rows = _rag_rows(("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"))
    clone = _clone(rows)
    assert clone["titles"] == ["Byron"] and clone["backfilled_index"] == []


def test_clones_require_no_chunk():
    rows = _rag_rows(("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"))
    row = _row(rows, 0)
    assert build.make_unanswerable(row | {"required_index": [0]}, build.BackfillPool(rows))["required_index"] == []
    assert "required_index" not in build.make_unanswerable(row, build.BackfillPool(rows))


def test_excluded_documents_are_not_drawn_again():
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Ada Lovelace (play)", "Ada Lovelace (film)"], ["A play about Ada Lovelace.", "A film."], [], ""),
    )
    assert _clone(rows)["retrieved_documents"][0] == "A play about Ada Lovelace."
    excluded = frozenset({"A play about Ada Lovelace."})
    assert _clone(rows, excluded=excluded)["retrieved_documents"][0] == "A film."


def test_replacement_takes_over_a_positional_label():
    rows = _rag_rows(
        ("q1", ["Table 1", "Paragraph 1"], ["| gold |", "text"], [0], "5"),
        ("q2", ["Paragraph 1", "Table 1"], ["other text", "| other table |"], [], ""),
    )
    clone = _clone(rows)
    assert clone["titles"] == ["Table 1", "Paragraph 1"]
    assert clone["retrieved_documents"][0] == "| other table |"


def test_backfill_skips_other_chunks_of_the_removed_file():
    rows = _rag_rows(
        ("q1", ["report.pdf", "other.pdf"], ["Ada was born in London.", "b"], [0], "London"),
        (
            "q2",
            ["notes.pdf", "report.pdf [2]", "misc.pdf"],
            ["x", "Ada Lovelace was born in the capital.", "Ada Lovelace's life was short."],
            [],
            "",
        ),
    )
    assert _clone(rows)["titles"] == ["misc.pdf", "other.pdf"]


def test_clones_renumber_repeated_file_names():
    rows = _rag_rows(
        (
            "q1",
            ["report.pdf", "report.pdf [2]", "notes.pdf", "report.pdf [3]"],
            ["Ada was born in London.", "a", "b", "c"],
            [0],
            "London",
        ),
        ("q2", ["misc.pdf", "misc.pdf [2]"], ["x", "Ada Lovelace's life was short."], [], ""),
    )
    # No numbered name without its predecessors: "misc.pdf [2]" arrives alone.
    assert _clone(rows)["titles"] == ["misc.pdf", "report.pdf", "notes.pdf", "report.pdf [2]"]


def test_title_hashes_are_not_repeat_numbers():
    assert build.base_title("Churchill est un féroce opposant [995327580172]").endswith("[995327580172]")
    assert build.base_title("report.pdf [12]") == "report.pdf"


def test_parse_context_verdict():
    documents = ["Ada was born in London.", "Byron wrote poems."]
    answerable = '{"answerable": true, "evidence": ["born in London"], "missing": "", "reason": "x"}'
    verdict = build.parse_context_verdict(answerable, documents)
    assert (verdict["verdict"], verdict["evidence_chunks"]) == ("answerable", [0])
    # A quote that is not in the documents does not make the row answerable.
    invented = '{"answerable": true, "evidence": ["born in Paris"], "missing": "", "reason": "x"}'
    assert build.parse_context_verdict(invented, documents)["verdict"] == "ambiguous"
    missing = '<think>{"answerable": true}</think>{"answerable": false, "evidence": [], "missing": "birthplace"}'
    assert build.parse_context_verdict(missing, documents)["verdict"] == "unanswerable"
    assert build.parse_context_verdict('{"answerable": false, "missing": ""}', documents)["verdict"] == "ambiguous"
    assert build.parse_context_verdict("no verdict", documents)["verdict"] == "unparsed"


class FakeJudge:
    """Says answerable, quoting it, while the context holds ``leak``."""

    model = cache_id = "fake"
    legacy_cache_id = None

    def __init__(self, leak):
        self.leak, self.calls = leak, 0

    def __call__(self, query, answer, context):
        self.calls += 1
        if self.leak in context:
            return json.dumps({"answerable": True, "evidence": [self.leak], "missing": "", "reason": ""})
        return json.dumps({"answerable": False, "evidence": [], "missing": "the birthplace", "reason": ""})


def _check(rows, judge, tmp_path, max_retries=2):
    pool = build.BackfillPool(rows)
    sources = {"q1": _row(rows, 0)}
    clones = {"q1": build.make_unanswerable(sources["q1"], pool)}
    cache = build.VerdictCache(tmp_path / "verdicts.jsonl")
    return build.check_clones(clones, sources, pool, judge, cache, concurrency=2, max_retries=max_retries)


def test_a_replacement_holding_the_answer_is_drawn_again(tmp_path):
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Ada Lovelace (play)", "Ada Lovelace (film)"], ["Ada Lovelace: the capital.", "A film."], [], ""),
    )
    final, counts = _check(rows, FakeJudge("the capital"), tmp_path)
    assert final["q1"]["retrieved_documents"][0] == "A film."
    assert final["q1"]["context_check"] == "unanswerable" and final["q1"]["context_missing"] == "the birthplace"
    assert counts == {"unanswerable_after_1_retries": 1}


def test_a_native_chunk_holding_the_answer_keeps_the_row_answerable(tmp_path):
    rows = _rag_rows(
        (
            "q1",
            ["Ada Lovelace", "Byron"],
            ["Ada was born in London.", "Ada's birthplace: the capital."],
            [0],
            "London",
        ),
        ("q2", ["Ada Lovelace (play)"], ["A play about Ada Lovelace."], [], ""),
    )
    judge = FakeJudge("the capital")
    final, counts = _check(rows, judge, tmp_path)
    assert final["q1"]["supporting_index"] == [0] and final["q1"]["answer"] == "London"
    assert final["q1"]["context_check"] == "answerable" and not final["q1"]["synthetic_unanswerable"]
    assert counts == {"kept_answerable_answerable": 1} and judge.calls == 1
    # The verdict is cached: a second build does not call the judge again.
    _check(rows, judge, tmp_path)
    assert judge.calls == 1


def test_judge_errors_leave_the_row_out_and_are_not_cached(tmp_path):
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Ada Lovelace (play)"], ["A play about Ada Lovelace."], [], ""),
    )

    class DownJudge:
        model = cache_id = "down"

        def __call__(self, *args):
            raise ConnectionError("no route")

    final, counts = _check(rows, DownJudge(), tmp_path)
    assert final == {} and counts == {"error": 1}
    assert build.VerdictCache(tmp_path / "verdicts.jsonl").verdicts == {}


def test_an_unreadable_verdict_keeps_the_row_answerable_and_is_cached(tmp_path):
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Ada Lovelace (play)"], ["A play about Ada Lovelace."], [], ""),
    )

    class SloppyJudge:
        model = cache_id = "sloppy"
        calls = 0

        def __call__(self, *args):
            self.calls += 1
            return '{"answerable": false, "evidence": ["x"] "missing": "y"}'

    judge = SloppyJudge()
    final, counts = _check(rows, judge, tmp_path)
    assert final["q1"]["context_check"] == "unparsed" and final["q1"]["supporting_index"] == [0]
    assert counts == {"kept_answerable_unparsed": 1}
    _check(rows, judge, tmp_path)
    assert judge.calls == 1


def _jev_response(choice, supported):
    return {
        "model": "typesafe/jev-test",
        "answers": {
            "answerability": {"type": "choice", "choice": choice, "probabilities": {choice: 0.9}},
            "reference_answer_supported": {"type": "noul", "noul": supported},
        },
    }


def test_parse_jev_answers():
    assert build.parse_jev_answers(_jev_response("unanswerable", 0.1))["verdict"] == "unanswerable"
    # One fact of two is there: refusing is still the right answer.
    assert build.parse_jev_answers(_jev_response("partially_answerable", 0.2))["verdict"] == "unanswerable"
    assert build.parse_jev_answers(_jev_response("partially_answerable", 0.6))["verdict"] == "reference_supported"
    assert build.parse_jev_answers(_jev_response("answerable", 0.1))["verdict"] == "answerable"
    assert build.parse_jev_answers({"answers": {}})["verdict"] == "unparsed"
    # Invalid answers must not pass as unanswerable.
    for choice, supported in [
        ("unknown", 0.1),
        ("unanswerable", 1.5),
        ("unanswerable", -0.1),
        ("unanswerable", float("nan")),
    ]:
        assert build.parse_jev_answers(_jev_response(choice, supported))["verdict"] == "unparsed"


class FakeJev:
    model = cache_id = "fake-jev"

    def __init__(self, responses):
        self.responses, self.calls = responses, 0

    def __call__(self, clone):
        self.calls += 1
        return self.responses[str(clone["id"])]


def test_second_check_sends_back_the_clones_jev_does_not_confirm(tmp_path):
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Ada Lovelace", "Babbage"], ["Ada died in Marylebone.", "c"], [0], "Marylebone"),
        ("q3", ["Ada Lovelace (play)"], ["A play about Ada Lovelace."], [], ""),
    )
    pool = build.BackfillPool(rows)
    sources = {r: _row(rows, i) for i, r in enumerate(("q1", "q2"))}
    final = {r: build.make_unanswerable(row, pool) | {"context_check": "unanswerable"} for r, row in sources.items()}
    jev = FakeJev({"q1": _jev_response("partially_answerable", 0.2), "q2": _jev_response("answerable", 0.9)})
    cache = build.VerdictCache(tmp_path / "jev.jsonl")
    counts = build.second_check(final, sources, jev, cache, concurrency=2)
    assert counts == {"jev_unanswerable": 1, "kept_answerable_jev_answerable": 1}
    assert final["q1"]["synthetic_unanswerable"] and final["q1"]["jev_answerability"] == "partially_answerable"
    assert final["q2"]["supporting_index"] == [0] and final["q2"]["context_check"] == "jev_answerable"
    # Cached: a second pass does not call Jev again.
    final = {r: build.make_unanswerable(row, pool) | {"context_check": "unanswerable"} for r, row in sources.items()}
    build.second_check(final, sources, jev, cache, concurrency=2)
    assert jev.calls == 2


def test_build_keeps_required_index(tmp_path, monkeypatch):
    from argparse import Namespace

    from datasets import Dataset

    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Babbage", "Paris"], ["Babbage built engines.", "Paris is large."], [0, 1], "engines"),
    )
    source = Dataset.from_dict(rows | {"query": [QUERY] * 2, "required_index": [[0], [0]]})
    monkeypatch.setattr(build, "load_dataset", lambda *args, **kwargs: source)
    monkeypatch.setattr(build, "hash_unit", lambda row_id: 0.0 if row_id == "q1" else 1.0)
    args = Namespace(output=tmp_path, limit=None, drop_ratio=0.5)
    build.build_subset("openrag_bench", args, judge=None, jev=None)
    out = {r["id"]: r for r in Dataset.from_parquet(str(tmp_path / "openrag_bench" / "test.parquet"))}
    assert out["q1"]["synthetic_unanswerable"] and out["q1"]["required_index"] == []
    assert out["q2"]["required_index"] == [0]


def test_pool_language_overrides_the_guess():
    # "1,462" is 1462 in English and 1.462 in French: the language decides
    # whether a chunk stating 1462 gives the answer away.
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada had 1,462 letters.", "b"], [0], "1,462"),
        ("q2", ["Ada Lovelace letters"], ["Ada Lovelace wrote 1462 letters."], [], ""),
    )
    row = _row(rows, 0) | {"query": "How many letters did Ada Lovelace write to Kénitra?"}
    guessed = build.make_unanswerable(row, build.BackfillPool(rows))  # "Kénitra" reads as French
    assert guessed["retrieved_documents"][0] == "Ada Lovelace wrote 1462 letters."
    assert build.make_unanswerable(row, build.BackfillPool(rows, language="en"))["retrieved_documents"] == ["b"]


def test_context_judge_settings_name_the_cache():
    base = build.context_judge_cache_id("m", 1024, None)
    assert base.startswith("m:") and base == build.context_judge_cache_id("m", 1024, None)
    assert base != build.context_judge_cache_id("m", 6000, None) != build.context_judge_cache_id("m", 1024, False)


def test_legacy_verdicts_are_reused_only_when_asked(tmp_path):
    rows = _rag_rows(
        ("q1", ["Ada Lovelace", "Byron"], ["Ada was born in London.", "b"], [0], "London"),
        ("q2", ["Ada Lovelace (play)"], ["A play about Ada Lovelace."], [], ""),
    )
    clone = _clone(rows)
    cache = build.VerdictCache(tmp_path / "verdicts.jsonl")
    calls = []

    def call(clone, context):
        calls.append(clone["id"])
        return {"verdict": "unanswerable", "missing": "the birthplace"}

    build.cached_verdict(clone, cache, "m", call)  # a verdict cached the old way, under the model name
    assert build.cached_verdict(clone, cache, "m:settings", call)["verdict"] == "unanswerable"
    assert len(calls) == 2  # other settings: the judge is called again
    cache = build.VerdictCache(tmp_path / "legacy.jsonl")
    build.cached_verdict(clone, cache, "m", call)
    record = build.cached_verdict(clone, cache, "m:settings", call, legacy_cache_id="m")
    assert len(calls) == 3 and record["model"] == "m:settings"
    assert build.cached_verdict(clone, build.VerdictCache(tmp_path / "legacy.jsonl"), "m:settings", call)
    assert len(calls) == 3  # copied under the new key


def test_every_subset_has_a_pinned_source():
    assert set(build.SOURCE_DATASETS) == set(build.DATASET_SUBSETS)
    assert all(revision for _, _, revision in build.SOURCE_DATASETS.values())


def test_selection_keeps_listed_rows_in_file_order(tmp_path):
    from datasets import Dataset

    rows = Dataset.from_dict({"id": ["a", "b", "c"], "query": ["qa", "qb", "qc"]})
    (tmp_path / "ids.txt").write_text("c\na\n")
    selected, info = build.select_rows(rows, tmp_path / "ids.txt")
    assert selected["id"] == ["c", "a"] and selected["query"] == ["qc", "qa"]
    assert info["rows"] == 2 and info["file"] == "ids.txt"


def test_selection_refuses_unknown_or_repeated_ids(tmp_path):
    import pytest
    from datasets import Dataset

    rows = Dataset.from_dict({"id": ["a", "b"]})
    for text in ("a\nz\n", "a\na\n"):
        (tmp_path / "ids.txt").write_text(text)
        with pytest.raises(SystemExit):
            build.select_rows(rows, tmp_path / "ids.txt")


def test_selections_exist_for_known_subsets():
    from pathlib import Path

    assert set(build.SOURCE_SELECTIONS) <= set(build.DATASET_SUBSETS)
    for name in build.SOURCE_SELECTIONS.values():
        assert (Path(build.__file__).with_name(name)).is_file()
