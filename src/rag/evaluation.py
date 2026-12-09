"""Scoring helpers for the evaluation (kept free of model code so they are unit-testable)."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from .generate import REFUSAL

# Phrases that count as "the model declined to answer".
REFUSAL_MARKERS = (
    REFUSAL,
    "could not find",
    "couldn't find",
    "cannot find",
    "can't find",
    "not found in the",
    "not mentioned in",
    "not specified",
    "not stated in",
    "not provided in",
    "does not specify",
    "does not mention",
    "doesn't specify",
    "doesn't mention",
    "no information",
    "i don't know",
    "i do not know",
    "i don't have",
    "i do not have",
    "i'm not sure",
    "i am not sure",
    "not able to provide",
    "unable to provide",
    "cannot provide",
    "can't provide",
)


def normalize(text: str) -> str:
    """Lowercase, unify dashes and whitespace, drop markdown emphasis."""
    text = text.lower().replace("*", "")
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)  # en/em dashes, minus
    text = re.sub(r"\s*-\s*", "-", text)  # "1 – 15" -> "1-15"
    text = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", text)  # "15th" -> "15"
    text = re.sub(r"\b(\d{1,2}) of ", r"\1 ", text)  # "15 of may" -> "15 may"
    return re.sub(r"\s+", " ", text).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word phrase match on normalized text ("1" does not match "10")."""
    p = normalize(phrase)
    if not p:
        return False
    pattern = re.escape(p)
    if p[0].isalnum():
        pattern = r"(?<![\w])" + pattern
    if p[-1].isalnum():
        pattern += r"(?![\w])"
    return re.search(pattern, normalize(text)) is not None

def keyfact_recall(answer: str, must_include: list[list[str]]) -> float:
    """Fraction of key facts present, excluding citation metadata."""

    answer = strip_citations(answer)

    if not must_include:
        return 1.0

    hits = sum(
        any(contains_phrase(answer, alt) for alt in fact)
        for fact in must_include
    )

    return hits / len(must_include)

def is_refusal(answer: str) -> bool:
    ans = normalize(strip_citations(answer))
    return any(m in ans for m in REFUSAL_MARKERS)


def auto_correct(item: dict, answer: str) -> bool:
    """Deterministic correctness: all key facts for answerable questions, refusal otherwise.

    For answerable questions a refusal ("... does not specify whether it includes lab
    sessions") is wrong even if a key-fact string happens to appear in it.
    """
    if not item.get("answerable", True):
        return is_refusal(answer)
    return keyfact_recall(answer, item["must_include"]) == 1.0 and not is_refusal(answer)


def gold_rank(item: dict, chunks: list[dict]) -> int | None:
    """1-based rank of the first retrieved chunk from the gold document/section."""
    gold = item.get("gold")
    if not gold:
        return None
    for rank, c in enumerate(chunks, 1):
        if c["id"].split(":")[0] == gold["doc"] and gold["section"].lower() in c["section"].lower():
            return rank
    return None

def _course_code(document: str) -> str | None:
    """Extract a BTH course code from a syllabus filename or document ID."""
    match = re.match(
        r"^([A-Z]{2}\d{4})(?![A-Z0-9])",
        document,
        re.IGNORECASE,
    )
    return match.group(1).upper() if match else None


def course_retrieval_status(item: dict, chunks: list[dict]) -> str | None:
    """Classify the top result for answerable syllabus questions only."""
    if not item.get("answerable", True):
        return None

    expected = _course_code(
        (item.get("gold") or {}).get("doc", "")
    )

    if expected is None:
        return None

    if not chunks:
        return "no_result"

    actual = _course_code(
        chunks[0]["id"].split(":", 1)[0]
    )

    if actual is None:
        return "non_syllabus"

    return (
        "correct_course"
        if actual == expected
        else "wrong_course"
    )

# Complete citation format produced by format_context().
CITATION_RE = re.compile(
    r"\[(?P<number>\d+)\] \(source: (?P<source>[^\n]+?), "
    r"page (?P<page>\d+), section: "
    r"(?P<section>(?:[^()\n]|\([^()\n]*\))+)\)"
)

CITATION_POLICY = "document-section-v1"


def strip_citations(answer: str) -> str:
    """Keep citation metadata out of answer correctness scoring."""
    return re.sub(
        r"\[\d+\]", "", CITATION_RE.sub("", answer)
    ).strip()


def cited_evidence(
    item: dict,
    answer: str,
    context: str | None,
) -> str | None:
    """Return cited evidence if exact headers exist and at least one matches gold."""

    gold = item.get("gold")

    if not item.get("answerable", True) or not gold or not context:
        return None

    if is_refusal(strip_citations(answer)):
        return None

    citations = list(CITATION_RE.finditer(answer))

    if not citations or len(citations) != len(
        re.findall(r"\[\d+\]", answer)
    ):
        return None

    headers = [
        m for m in CITATION_RE.finditer(context)
        if (m.start() == 0 or context[m.start() - 1] == "\n")
        and (m.end() == len(context) or context[m.end()] == "\n")
    ]

    passages = {}

    for i, header in enumerate(headers):
        end = (
            headers[i + 1].start()
            if i + 1 < len(headers)
            else len(context)
        )

        passages[header.group(0)] = context[
            header.start():end
        ].strip()

    if any(c.group(0) not in passages for c in citations):
        return None

    if not any(
        c.group("source").removesuffix(".pdf") == gold["doc"]
        and gold["section"].casefold()
        in c.group("section").casefold()
        for c in citations
    ):
        return None

    return "\n\n".join(
        dict.fromkeys(passages[c.group(0)] for c in citations)
    )


def score_citation_support(
    item: dict,
    answer: str,
    context: str | None,
    judge,
) -> int:
    """Require a correct answer supported by the cited passages alone."""

    evidence = cited_evidence(item, answer, context)

    if evidence is None:
        return 0

    grade = judge.grade(
        item["question"],
        item["answer"],
        strip_citations(answer),
        evidence,
    )

    if (
        grade.get("correct") not in (0, 1)
        or grade.get("faithful") not in (0, 1)
    ):
        raise ValueError("Invalid citation judge score")

    return int(
        grade["correct"] == 1
        and grade["faithful"] == 1
    )

# ---------------------------------------------------------------- LLM judge
JUDGE_PROMPT = """You are grading a question-answering system about university documents.

Question: {question}
Reference answer: {reference}
System answer: {answer}
{context_block}
Grade the system answer. Reply with JSON only, filling the fields in this order:
{{"unsupported_claims": [<claims in the system answer that the context does not support or that contradict it>],
  "reason": "<one short sentence about correctness>",
  "correct": 0 or 1,
  "faithful": {faithful_spec}}}

- "correct" = 1 if the system answer gives the same essential facts as the reference answer
  (wording may differ; extra correct detail is fine). If the reference says the information is
  not in the documents, "correct" = 1 only if the system says it cannot find / does not know it.
- "faithful" = {faithful_def}
"""


def _as_grade(parsed) -> dict:
    """The model sometimes wraps the grade object in a list: [{...}]."""
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict) or "correct" not in parsed:
        raise json.JSONDecodeError("unexpected judge output", str(parsed), 0)
    return parsed


class GeminiJudge:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str, model: str):
        self.api_key, self.model = api_key, model

    def _call(self, prompt: str) -> dict:
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "maxOutputTokens": 4000,  # newer models spend tokens on thinking first
            },
        }).encode()
        req = urllib.request.Request(
            self.URL.format(model=self.model),
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
                text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
                return _as_grade(json.loads(text))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise
            except (KeyError, json.JSONDecodeError, TimeoutError, urllib.error.URLError):
                if attempt == 4:
                    raise
            time.sleep(5 * 2**attempt)
        raise RuntimeError("unreachable")

    def grade(self, question: str, reference: str, answer: str, context: str | None) -> dict:
        if context is None:
            context_block, f_spec, f_def = "", "null", "null (no context was used); leave unsupported_claims empty."
        else:
            context_block = f"\nRetrieved context given to the system:\n{context}\n"
            f_spec = "0 or 1"
            f_def = (
                "1 if unsupported_claims is empty, i.e. every factual claim in the system answer "
                "(every number, grade, date, name) is stated in the retrieved context; 0 if any "
                "claim is missing from or contradicts the context. A refusal counts as faithful."
            )
        return self._call(JUDGE_PROMPT.format(
            question=question, reference=reference, answer=answer,
            context_block=context_block, faithful_spec=f_spec, faithful_def=f_def,
        ))

def _extract_json(text: str):
    """Local models often add prose or ```json fences around the JSON."""
    text = re.sub(r"```(?:json)?", "", text)
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise json.JSONDecodeError("no JSON found", text, 0)
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


class HFJudge(GeminiJudge):
    """Local judge via transformers (e.g. Qwen2.5-14B-Instruct on an A100).

    Inherits grade() from GeminiJudge, so the prompt and the grading
    logic are identical for both judges. Only the model call differs.
    """

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="auto"
        )
        self.model.eval()

    def _call(self, prompt: str) -> dict:
        messages = [
            {"role": "system", "content": "You are a strict grader. Reply with a single JSON object only."},
            {"role": "user", "content": prompt},
        ]
        inputs = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=500, do_sample=False)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return _as_grade(_extract_json(text))

class OllamaJudge(GeminiJudge):
    """Local quantized LLM judge using the Ollama API."""

    def __init__(self, model_name: str):
        self.model = model_name

    def _call(self, prompt: str) -> dict:
        from . import config

        body = json.dumps({
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict grader. "
                        "Reply with a single JSON object only."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": 500,
                "num_ctx": 4096,
            },
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{config.OLLAMA_URL}/api/chat",
            data=body,
            headers={
                "Content-Type": "application/json"
            },
        )

        with urllib.request.urlopen(
            req, timeout=300
        ) as response:
            result = json.loads(response.read())

        grade = _as_grade(
            _extract_json(result["message"]["content"])
        )

        if grade.get("correct") not in (0, 1):
            raise ValueError("Invalid correctness score")

        if "faithful" not in grade or (
            grade["faithful"] not in (0, 1, None)
        ):
            raise ValueError("Invalid faithfulness score")

        return grade
        
def get_judge():
    """Select the configured evaluation judge."""
    import os
    from . import config

    if config.JUDGE_BACKEND == "ollama":
        return OllamaJudge(config.JUDGE_MODEL)

    if config.JUDGE_BACKEND == "hf":
        return HFJudge(config.JUDGE_MODEL)

    if config.JUDGE_BACKEND == "gemini":
        return GeminiJudge(
            os.environ["GEMINI_API_KEY"],
            config.JUDGE_MODEL,
        )

    raise ValueError(
        f"Unknown judge backend: {config.JUDGE_BACKEND}"
    )
