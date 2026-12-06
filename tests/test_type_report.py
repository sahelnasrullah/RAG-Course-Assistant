
"""Verify category-specific evaluation without a real LLM."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner():
    path = (
        Path(__file__).resolve().parents[1]
        / "eval"
        / "run_eval.py"
    )

    spec = importlib.util.spec_from_file_location(
        "rag_eval_runner", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_per_type_report(runner, tmp_path, monkeypatch):
    kinds = [
        "single_fact",
        "single_fact",
        "table",
        "course_specific",
        "rule",
        "unanswerable",
    ]

    refusal = (
        "I could not find this in the provided documents."
    )

    questions = [
        {
            "id": str(i),
            "type": kind,
            "question": f"Question {i}?",
            "answerable": kind != "unanswerable",
            "must_include": (
                [] if kind == "unanswerable"
                else [["3 credits"]]
            ),
        }
        for i, kind in enumerate(kinds)
    ]

    rows = []

    for system in ("rag", "norag"):
        for q in questions:

            if q["type"] == "rule":
                continue

            answer = (
                refusal if q["id"] in ("1", "5")
                else "3 credits"
            )

            if system == "norag":
                answer = "wrong"

            row = {
                "id": q["id"],
                "system": system,
                "model": "mock",
                "answer": answer,
                "context": None,
                "latency_s": 0.1,
            }

            if q["id"] == "0":
                row["judge"] = {
                    "correct": int(system == "rag"),
                    "faithful": 1,
                }

            rows.append(row)

    data = "".join(
        json.dumps(r) + "\n"
        for r in rows
    )

    (tmp_path / "final.jsonl").write_text(
        data, encoding="utf-8"
    )

    (tmp_path / "old.jsonl").write_text(
        data, encoding="utf-8"
    )

    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    monkeypatch.setattr(
        runner,
        "load_questions",
        lambda: questions,
    )

    runner.cmd_report(SimpleNamespace(tag=["final"]))

    report = (tmp_path / "summary.md").read_text(
        encoding="utf-8"
    )

    assert "## Correctness by question type" in report

    assert (
        "| final | RAG | single_fact | 2/2 | 50% (1/2) | "
        "100% (1/1) | 1/2 | 50% (1/2) | - |"
    ) in report

    assert (
        "| final | LLM only | single_fact | 2/2 | "
        "0% (0/2) | 0% (0/1) | 1/2 | 0% (0/2) | - |"
    ) in report

    assert (
        "| final | RAG | unanswerable | 1/1 | "
        "100% (1/1) | - | 0/1 | - | 100% (1/1) |"
    ) in report

    assert (
        "| final | RAG | rule | 0/1 | - | - | 0/0 | - | - |"
    ) in report

    for kind in kinds:
        assert f"| final | RAG | {kind} |" in report

    assert "| old |" not in report


def test_unclassified_question(runner):
    qs = {
        "x": {
            "must_include": [["3 credits"]]
        }
    }

    rows = [
        {
            "id": "x",
            "answer": "3 credits",
        }
    ]

    result = runner.per_type_rows(
        "test", "RAG", rows, qs
    )

    assert (
        "| test | RAG | unclassified | 1/1 | "
        "100% (1/1) | - | 0/1 | 0% (0/1) | - |"
    ) in result


def test_missing_result_tag(
    runner, tmp_path, monkeypatch
):
    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    monkeypatch.setattr(
        runner,
        "load_questions",
        lambda: [],
    )

    with pytest.raises(
        SystemExit, match="Missing result tags"
    ):
        runner.cmd_report(
            SimpleNamespace(tag=["missing"])
        )
