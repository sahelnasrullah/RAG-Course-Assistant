"""Tests for local Ollama judge integration."""

import json
from unittest.mock import patch

from rag import config
from rag.evaluation import OllamaJudge, get_judge


def test_ollama_judge_selection(monkeypatch):
    monkeypatch.setattr(
        config, "JUDGE_BACKEND", "ollama"
    )

    monkeypatch.setattr(
        config, "JUDGE_MODEL", "qwen2.5:14b"
    )

    judge = get_judge()

    assert isinstance(judge, OllamaJudge)
    assert judge.model == "qwen2.5:14b"


def test_ollama_judge_grade():
    judge = OllamaJudge("qwen2.5:14b")

    response = {
        "message": {
            "content": json.dumps({
                "unsupported_claims": [],
                "reason": "The answer is supported.",
                "correct": 1,
                "faithful": 1,
            })
        }
    }

    with patch(
        "rag.evaluation.urllib.request.urlopen"
    ) as urlopen:

        urlopen.return_value.__enter__.return_value.read.return_value = (
            json.dumps(response).encode("utf-8")
        )

        grade = judge.grade(
            "How many credits?",
            "3 credits",
            "3 credits",
            "Assignment: 3 credits",
        )

        body = json.loads(
            urlopen.call_args.args[0].data
        )

        assert grade["correct"] == 1
        assert grade["faithful"] == 1
        assert body["format"] == "json"
        assert body["options"]["temperature"] == 0
        assert body["model"] == "qwen2.5:14b"


def test_ollama_judge_invalid_score():
    import pytest

    judge = OllamaJudge("qwen2.5:14b")

    response = {
        "message": {
            "content": json.dumps({
                "correct": 8,
                "faithful": 1,
            })
        }
    }

    with patch(
        "rag.evaluation.urllib.request.urlopen"
    ) as urlopen:

        urlopen.return_value.__enter__.return_value.read.return_value = (
            json.dumps(response).encode("utf-8")
        )

        with pytest.raises(ValueError):
            judge.grade(
                "Question",
                "Reference",
                "Answer",
                "Context",
            )