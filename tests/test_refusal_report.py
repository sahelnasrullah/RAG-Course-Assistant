
"""Check refusal reporting without running a retrieval model or LLM."""

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("answerable, unanswerable, expected", [
    (
        [
            "3 credits",
            "I could not find this in the provided documents.",
        ],
        [
            "I could not find this in the provided documents.",
            "A guess",
        ],
        ("50% (1/2)", "50% (1/2)"),
    ),
    (
        ["3 credits"],
        [],
        ("-", "0% (0/1)"),
    ),
    (
        [],
        ["I could not find this in the provided documents."],
        ("100% (1/1)", "-"),
    ),
])
def test_refusal_columns(
    tmp_path,
    monkeypatch,
    answerable,
    unanswerable,
    expected,
):
    path = (
        Path(__file__).resolve().parents[1]
        / "eval"
        / "run_eval.py"
    )

    spec = importlib.util.spec_from_file_location(
        "rag_eval_runner", path
    )

    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    questions = []
    rows = []

    for flag, answers in [
        (True, answerable),
        (False, unanswerable),
    ]:
        for answer in answers:
            qid = str(len(questions))

            questions.append({
                "id": qid,
                "question": "Question?",
                "answerable": flag,
                "must_include": [["3 credits"]] if flag else [],
            })

            for system in ("rag", "norag"):
                rows.append({
                    "id": qid,
                    "system": system,
                    "model": "mock",
                    "answer": answer,
                    "context": None,
                    "latency_s": 0.1,
                })

    (tmp_path / "test.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    monkeypatch.setattr(
        runner,
        "load_questions",
        lambda: questions,
    )

    runner.cmd_report(None)

    report = (tmp_path / "summary.md").read_text(
        encoding="utf-8"
    )

    header = next(
        line for line in report.splitlines()
        if line.startswith("| Run | System |")
    )

    columns = [
        cell.strip()
        for cell in header.strip("|").split("|")
    ]

    for system in ("RAG", "LLM only"):
        line = next(
            line for line in report.splitlines()
            if line.startswith(f"| test (`mock`) | {system} |")
        )

        cells = [
            cell.strip()
            for cell in line.strip("|").split("|")
        ]

        assert len(cells) == len(columns)

        assert cells[
            columns.index("Refused unanswerable")
        ] == expected[0]

        assert cells[
            columns.index("False refusal (answerable)")
        ] == expected[1]
