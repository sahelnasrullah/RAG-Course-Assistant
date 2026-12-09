
"""Tests for the course confusion evaluation metric."""

import pytest

from rag.evaluation import course_retrieval_status


@pytest.mark.parametrize("item, ids, expected", [
    (
        {"gold": {"doc": "DV2658_syllabus"}},
        ["DV2658_syllabus:0:0"],
        "correct_course",
    ),
    (
        {"gold": {"doc": "DV2658_syllabus"}},
        [
            "DV2618 - Applied AI:0:0",
            "DV2658_syllabus:1:0",
        ],
        "wrong_course",
    ),
    (
        {"gold": {"doc": "DV2658_syllabus"}},
        ["BTH_Study_administrative_rules:0:0"],
        "non_syllabus",
    ),
    (
        {"gold": {"doc": "DV2658_syllabus"}},
        [],
        "no_result",
    ),
    (
        {"gold": {"doc": "MS2506 - Bayesian Statistics"}},
        ["MS2506 - Bayesian Statistics:0:0"],
        "correct_course",
    ),
    (
        {"gold": {"doc": "BTH_Study_administrative_rules"}},
        ["DV2658_syllabus:0:0"],
        None,
    ),
    (
        {"answerable": False},
        ["DV2658_syllabus:0:0"],
        None,
    ),
])
def test_course_retrieval_status(item, ids, expected):
    chunks = [{"id": cid} for cid in ids]

    assert course_retrieval_status(item, chunks) == expected
