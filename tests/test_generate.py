
"""Prompt and deterministic decoding tests; no model downloads required."""

import json
from unittest.mock import MagicMock, patch

from rag.generate import (
    HFGenerator,
    OllamaGenerator,
    REFUSAL,
    build_messages,
)


def test_rag_prompt_requires_grounded_document_citations():
    chunk = {
        "source": "DV2658_syllabus.pdf",
        "page": 2,
        "section": "Assessment and grading",
        "text": "Module: Assignment | Credit: 3 credits",
    }

    messages = build_messages(
        "How many credits is the assignment?",
        [chunk],
    )

    system = messages[0]["content"]

    assert "Use ONLY" in system
    assert "document filename, page and section" in system
    assert "Copy each citation header exactly" in system
    assert "Do not invent citations" in system
    assert f"I {REFUSAL}." in system
    assert "Do not add citations to a refusal" in system

    assert (
        "[1] (source: DV2658_syllabus.pdf, page 2, "
        "section: Assessment and grading)"
    ) in messages[1]["content"]


def test_hf_generation_uses_greedy_decoding():
    generator = HFGenerator.__new__(HFGenerator)

    generator.torch = MagicMock()
    generator.tok = MagicMock()
    generator.model = MagicMock()

    inputs = {"input_ids": MagicMock()}
    inputs["input_ids"].shape = (1, 3)

    generator.tok.apply_chat_template.return_value.to.return_value = inputs
    generator.tok.decode.return_value = "Test answer"

    assert generator(
        build_messages("Question?", None)
    ) == "Test answer"

    assert generator.model.generate.call_args.kwargs[
        "do_sample"
    ] is False


def test_ollama_generation_uses_zero_temperature():
    generator = OllamaGenerator("test-model")

    with patch("rag.generate.urllib.request.urlopen") as urlopen:
        urlopen.return_value.__enter__.return_value.read.return_value = (
            b'{"message": {"content": "Test answer"}}'
        )

        assert generator(
            build_messages("Question?", None)
        ) == "Test answer"

        body = json.loads(urlopen.call_args.args[0].data)

        assert body["options"]["temperature"] == 0
