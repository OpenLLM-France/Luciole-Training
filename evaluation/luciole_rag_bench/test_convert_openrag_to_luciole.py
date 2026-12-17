import pytest

from convert_openrag_to_luciole import convert_row


def test_convert_openrag_row():
    def chunk(text, filename, role):
        return {"text": text, "filename": filename, "role": role}

    row = {
        "id": "q1",
        "question": "What was the revenue?",
        "answer": "5",
        "answerable": True,
        "contexts": [
            chunk("a", "report.pdf", "distractor"),
            chunk("b", "report.pdf", "gold"),
            chunk("c", "other.pdf", "gold_alternative"),
            chunk("d", "report.pdf", "topic"),
        ],
    }
    assert convert_row(row) == {
        "id": "q1",
        "query": "What was the revenue?",
        "retrieved_documents": ["a", "b", "c", "d"],
        "titles": ["report.pdf", "report.pdf [2]", "other.pdf", "report.pdf [3]"],
        "supporting_index": [1, 2],
        "required_index": [1],
        "answer": "5",
    }
    unanswerable = convert_row({**row, "answerable": False, "contexts": [chunk("a", "x.pdf", "distractor")]})
    assert (unanswerable["supporting_index"], unanswerable["answer"]) == ([], "")
    with pytest.raises(ValueError, match="answerable=False"):
        convert_row({**row, "answerable": False})
    # Evidence not retrieved ("reranked" split): unanswerable from its context.
    unretrieved = convert_row({**row, "contexts": [chunk("a", "x.pdf", "distractor")]})
    assert (unretrieved["supporting_index"], unretrieved["answer"]) == ([], "5")
