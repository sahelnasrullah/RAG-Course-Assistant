
"""Tests for citation validation and evidence-based scoring."""

from unittest.mock import Mock

import pytest

from rag.evaluation import (
    auto_correct,
    cited_evidence,
    keyfact_recall,
    score_citation_support,
)

from rag.generate import format_context


ITEM = {
    "question": "How many credits?",
    "answer": "3 credits",
    "must_include": [["3 credits"]],
    "gold": {
        "doc": "DV2658_syllabus",
        "section": "Assessment and grading",
    },
}

GOOD = (
    "[1] (source: DV2658_syllabus.pdf, page 2, "
    "section: Assessment and grading)"
)

BAD = (
    "[2] (source: DV2618_syllabus.pdf, page 2, "
    "section: Assessment and grading)"
)

CONTEXT = format_context([
    {
        "source": "DV2658_syllabus.pdf",
        "page": 2,
        "section": "Assessment and grading",
        "text": "Assignment: 3 credits",
    },
    {
        "source": "DV2618_syllabus.pdf",
        "page": 2,
        "section": "Assessment and grading",
        "text": "Assignment: 6 credits",
    },
])


@pytest.mark.parametrize("answer", [
    "3 credits",
    "3 credits [1]",
    "3 credits " + BAD,
    "3 credits " + GOOD.replace("page 2", "page 9"),
    "3 credits " + GOOD + " [9]",
    "I could not find this in the provided documents. " + GOOD,
])
def test_invalid_citation(answer):
    assert cited_evidence(ITEM, answer, CONTEXT) is None


def test_only_cited_passages_returned():
    evidence = cited_evidence(
        ITEM, "3 credits " + GOOD, CONTEXT
    )

    assert "Assignment: 3 credits" in evidence
    assert "Assignment: 6 credits" not in evidence


@pytest.mark.parametrize("correct, faithful, expected", [
    (1, 1, 1),
    (1, 0, 0),
    (0, 1, 0),
])
def test_citation_support(correct, faithful, expected):
    judge = Mock()

    judge.grade.return_value = {
        "correct": correct,
        "faithful": faithful,
    }

    assert score_citation_support(
        ITEM,
        "3 credits " + GOOD,
        CONTEXT,
        judge,
    ) == expected

    assert judge.grade.call_args.args[2] == "3 credits"
    assert "6 credits" not in judge.grade.call_args.args[3]


def test_invalid_citation_does_not_call_judge():
    judge = Mock()

    assert score_citation_support(
        ITEM,
        "3 credits [1]",
        CONTEXT,
        judge,
    ) == 0

    judge.grade.assert_not_called()


def test_citation_metadata_does_not_count_as_answer():
    item = {
        "must_include": [["DV2658"], ["2"]]
    }

    assert keyfact_recall(
        "Unknown. " + GOOD,
        item["must_include"],
    ) == 0

    assert not auto_correct(
        item, "Unknown. " + GOOD
    )
