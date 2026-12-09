"""Evaluation: retrieval quality, RAG vs. no-RAG answers, optional LLM judge.

    python eval/run_eval.py retrieval                 # Hit@k / MRR for dense, bm25, hybrid
    python eval/run_eval.py generate --tag qwen3b     # answers with and without RAG
    python eval/run_eval.py judge --tag qwen3b        # Gemini grades correctness/faithfulness
    python eval/run_eval.py report                    # writes eval/results/summary.md

`generate` and `judge` are resumable: finished rows in results/<tag>.jsonl are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag import config  # noqa: E402
from rag.evaluation import (  # noqa: E402
    CITATION_POLICY,
    auto_correct,
    cited_evidence,
    course_retrieval_status,
    gold_rank,
    is_refusal,
    keyfact_recall,
    score_citation_support,
    strip_citations,
)

QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS = ROOT / "eval" / "results"


def load_questions(limit: int | None = None) -> list[dict]:
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    return qs[:limit] if limit else qs

def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )

# ---------------------------------------------------------------- retrieval

def cmd_retrieval(args) -> None:
    from rag.retrieve import Retriever

    r = Retriever()
    qs = [q for q in load_questions(args.limit) if q.get("gold")]

    lines = [
        f"# Retrieval results\n",
        f"{len(qs)} answerable questions, {len(r.ids)} chunks, "
        f"embedding model `{config.EMBED_MODEL}`.\n",
        "| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 | "
        "Course confusion | Non-syllabus top-1 | No result |",
        "|---|---|---|---|---|---|---|---|",
    ]

    misses = {}

    for mode in ("dense", "bm25", "hybrid"):
        retrieved = [
            r.search(q["question"], 10, mode)
            for q in qs
        ]

        ranks = [
            gold_rank(q, chunks)
            for q, chunks in zip(qs, retrieved)
        ]

        statuses = [
            course_retrieval_status(q, chunks)
            for q, chunks in zip(qs, retrieved)
        ]

        eligible = [
            status for status in statuses
            if status is not None
        ]

        hit = lambda k: sum(
            1 for x in ranks if x and x <= k
        ) / len(ranks)

        mrr = sum(1 / x for x in ranks if x) / len(ranks)

        lines.append(
            f"| {mode} | {hit(1):.2f} | {hit(3):.2f} | "
            f"{hit(5):.2f} | {mrr:.2f} "
            f"| {_pct([s == 'wrong_course' for s in eligible])} "
            f"| {_pct([s == 'non_syllabus' for s in eligible])} "
            f"| {_pct([s == 'no_result' for s in eligible])} |"
        )

        misses[mode] = [
            (q["id"], x)
            for q, x in zip(qs, ranks)
            if not x or x > config.TOP_K
        ]

    lines.append(
        "\nCourse confusion: wrong-course top-1 results divided "
        "by all answerable syllabus questions. Non-syllabus and "
        "empty top-1 results are reported separately."
    )

    lines.append(
        f"\nQuestions whose gold chunk is not in the top "
        f"{config.TOP_K}:\n"
    )

    for mode, m in misses.items():
        lines.append(
            f"- {mode}: "
            + (
                ", ".join(
                    f"{i} (rank {x or '>10'})"
                    for i, x in m
                )
                or "none"
            )
        )

    RESULTS.mkdir(parents=True, exist_ok=True)

    (RESULTS / "retrieval.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))

# ---------------------------------------------------------------- generation
def cmd_generate(args) -> None:
    from rag.generate import build_messages, format_context, get_generator
    from rag.retrieve import Retriever

    out = RESULTS / f"{args.tag}.jsonl"
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = read_rows(out)
    done = {(r["id"], r["system"]) for r in rows}
    systems = args.systems.split(",")

    retriever = Retriever()
    generator = get_generator()
    for q in load_questions(args.limit):
        for system in systems:
            if (q["id"], system) in done:
                continue
            chunks = retriever.search(q["question"], args.k, args.mode) if system == "rag" else None
            t = time.time()
            answer = generator(build_messages(q["question"], chunks))
            row = {
                "id": q["id"],
                "system": system,
                "model": config.LLM_MODEL,
                "question": q["question"],
                "answer": answer,
                "latency_s": round(time.time() - t, 1),
                "retrieved": [c["id"] for c in chunks] if chunks else None,
                "context": format_context(chunks) if chunks else None,
                "citation_policy": CITATION_POLICY if system == "rag" else None,
                "gold_rank": gold_rank(q, chunks) if chunks else None,
            }
            rows.append(row)
            write_rows(out, rows)  # save after every answer so a crash loses nothing
            print(f"[{q['id']}/{system} {row['latency_s']}s] {answer[:110]!r}", flush=True)


# ---------------------------------------------------------------- judge

def cmd_judge(args) -> None:
    from rag.evaluation import get_judge

    config.load_dotenv()

    if (
        config.JUDGE_BACKEND == "gemini"
        and not os.getenv("GEMINI_API_KEY")
    ):
        raise SystemExit(
            "Set GEMINI_API_KEY to use the Gemini judge."
        )

    judge = get_judge()

    out = RESULTS / f"{args.tag}.jsonl"
    rows = read_rows(out)

    if not rows:
        raise SystemExit(
            f"No generated answers found: {out}"
        )

    qs = {q["id"]: q for q in load_questions()}

    for row in rows:
        q = qs[row["id"]]

        needs_citation = (
            row["system"] == "rag"
            and q.get("answerable", True)
            and row.get("citation_policy") == CITATION_POLICY
        )

        same_judge = (
            row.get("judge", {}).get("model")
            == config.JUDGE_MODEL
            and row.get("judge", {}).get("backend")
            == config.JUDGE_BACKEND
        )

        if (
            not args.force
            and same_judge
            and (
                not needs_citation
                or "citation_accuracy" in row
            )
        ):
            continue

        try:
            if args.force or not same_judge:
                row.pop("judge", None)
                row.pop("citation_accuracy", None)
                row.pop("citation_judge_model", None)

                grade = judge.grade(
                    q["question"],
                    q["answer"],
                    strip_citations(row["answer"]),
                    row["context"],
                )

                if grade.get("correct") not in (0, 1):
                    raise ValueError(
                        "Invalid judge correctness score"
                    )

                if row["context"] is None:
                    grade["faithful"] = None

                elif grade.get("faithful") not in (0, 1):
                    raise ValueError(
                        "Invalid judge faithfulness score"
                    )

                grade["model"] = config.JUDGE_MODEL
                grade["backend"] = config.JUDGE_BACKEND

                row["judge"] = grade

            if needs_citation:
                row["citation_accuracy"] = (
                    score_citation_support(
                        q,
                        row["answer"],
                        row["context"],
                        judge,
                    )
                )

                row["citation_judge_model"] = (
                    config.JUDGE_MODEL
                )

        except Exception as e:
            write_rows(out, rows)

            print(
                f"[{row['id']}/{row['system']}] "
                f"judge failed: {e}",
                flush=True,
            )

            continue

        write_rows(out, rows)

        print(
            f"[{row['id']}/{row['system']}] "
            f"{row['judge']}",
            flush=True,
        )

# ---------------------------------------------------------------- report
def _pct(xs: list) -> str:
    xs = [x for x in xs if x is not None]
    return f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs):.0f}/{len(xs)})" if xs else "-"

QUESTION_TYPES = (
    "single_fact",
    "table",
    "course_specific",
    "rule",
    "unanswerable",
)


def question_type(question: dict) -> str:
    kind = question.get("type")
    return kind if kind in QUESTION_TYPES else "unclassified"


def per_type_rows(
    run: str,
    system: str,
    rows: list[dict],
    qs: dict,
) -> list[str]:
    """Report correctness and coverage for each question category."""

    types = list(QUESTION_TYPES)

    if any(question_type(q) == "unclassified" for q in qs.values()):
        types.append("unclassified")

    lines = []

    for kind in types:
        group = [
            r for r in rows
            if question_type(qs[r["id"]]) == kind
        ]

        expected = sum(
            question_type(q) == kind
            for q in qs.values()
        )

        answerable = [
            r for r in group
            if qs[r["id"]].get("answerable", True)
        ]

        unanswerable = [
            r for r in group
            if not qs[r["id"]].get("answerable", True)
        ]

        judged = [
            (r.get("judge") or {}).get("correct")
            for r in group
        ]

        judged = [
            score for score in judged
            if score in (0, 1)
        ]

        auto = [
            auto_correct(qs[r["id"]], r["answer"])
            for r in group
        ]

        lines.append(
            f"| {run} | {system} | {kind} | {len(group)}/{expected} "
            f"| {_pct(auto)} | {_pct(judged)} | {len(judged)}/{len(group)} "
            f"| {_pct([is_refusal(r['answer']) for r in answerable])} "
            f"| {_pct([is_refusal(r['answer']) for r in unanswerable])} |"
        )

    return lines

def cmd_report(args) -> None:
    qs = {q["id"]: q for q in load_questions()}
    lines = ["# Generation results\n"]
    table = [
        "| Run | System | Correct (auto, answerable) | Key-fact recall | Refused unanswerable "
        "| False refusal (answerable) | Correct (judge, all) | Faithful (judge) | Avg latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    details = []
    citation_table = [
        "\n## Citation evaluation (answerable RAG questions)\n",
        "| Run | Citation match | Citation accuracy (judge) | Scored / eligible |",
        "|---|---|---|---|",
    ]

    type_table = [
        "\n## Correctness by question type\n",
        "| Run | System | Type | Generated / expected | Auto correct | Judge correct | Judged / generated | False refusal | Correct refusal |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    tags = getattr(args, "tag", None)
    paths = sorted(RESULTS.glob("*.jsonl"))

    if tags:
        paths = [
            path for path in paths
            if path.stem in tags
        ]

        missing = set(tags) - {path.stem for path in paths}

        if missing:
            raise SystemExit(
                f"Missing result tags: {', '.join(sorted(missing))}"
            )

    for path in paths:

        rows = read_rows(path)
        for system in ("rag", "norag"):
            rs = [r for r in rows if r["system"] == system]
            if not rs:
                continue
            ans = [r for r in rs if qs[r["id"]].get("answerable", True)]
            una = [r for r in rs if not qs[r["id"]].get("answerable", True)]
            judged = [r for r in rs if "judge" in r]
            recall = sum(keyfact_recall(r["answer"], qs[r["id"]]["must_include"]) for r in ans)
            recall_display = f"{recall / len(ans):.2f}" if ans else "-"
            table.append(
                f"| {path.stem} (`{rs[0]['model']}`) | {'RAG' if system == 'rag' else 'LLM only'} "
                f"| {_pct([auto_correct(qs[r['id']], r['answer']) for r in ans])} "
                f"| {recall_display} "
                f"| {_pct([is_refusal(r['answer']) for r in una])} "
                f"| {_pct([is_refusal(r['answer']) for r in ans])} "
                f"| {_pct([r['judge'].get('correct') for r in judged])} "
                f"| {_pct([r['judge'].get('faithful') for r in judged]) if system == 'rag' else 'n/a'} "
                f"| {sum(r['latency_s'] for r in rs) / len(rs):.1f}s |"
            )

            type_table.extend(per_type_rows(
                path.stem,
                "RAG" if system == "rag" else "LLM only",
                rs,
                qs,
            ))

            if system == "rag":
                eligible = [
                    r for r in ans
                    if r.get("citation_policy") == CITATION_POLICY
                ]

                matches = [
                    cited_evidence(
                        qs[r["id"]],
                        r["answer"],
                        r["context"],
                    ) is not None
                    for r in eligible
                ]

                scores = [
                    r.get("citation_accuracy")
                    for r in eligible
                ]

                scored = sum(s is not None for s in scores)

                citation_table.append(
                    f"| {path.stem} | {_pct(matches)} "
                    f"| {_pct(scores)} "
                    f"| {scored}/{len(eligible)} |"
                )

        details.append(f"\n## {path.stem}: per-question answers\n")
        details.append("| ID | Question | RAG answer | LLM-only answer |")
        details.append("|---|---|---|---|")
        by = {(r["id"], r["system"]): r for r in rows}
        for qid, q in qs.items():
            cells = []
            for system in ("rag", "norag"):
                r = by.get((qid, system))
                if not r:
                    cells.append("-")
                    continue
                mark = "✅" if auto_correct(q, r["answer"]) else "❌"
                cells.append(f"{mark} " + r["answer"].replace("\n", " ").replace("|", "\\|")[:220])
            details.append(f"| {qid} | {q['question']} | {cells[0]} | {cells[1]} |")

    lines += table
    lines.append(
        "\nCorrect (auto): every key fact from `questions.json` appears in the answer. "
        "Refused unanswerable: share of the unanswerable questions where the system said it "
        "could not find / does not know the answer. "
        "False refusal: share of answerable questions incorrectly refused "
        "(lower is better). "
        "Judge columns: graded by the configured LLM judge against the reference answer "
        "(correct) and the retrieved context (faithful)."
    )

    lines += type_table

    lines.append(
        "\nPer-type auto correctness uses key facts for answerable questions "
        "and correct refusals for unanswerable questions. Judge correctness "
        "uses scored answers only. Generated/expected and judged/generated "
        "show coverage. A dash means not applicable or no scored answers. "
        "Unclassified questions require dataset review."
    )


    lines += citation_table

    lines.append(
        "\nCitation match checks exact retrieved citation headers "
        "and the gold document/section. "
        "Citation accuracy additionally requires correctness and "
        "faithfulness when the judge sees only the cited passages. "
        "Missing or invalid citations and false refusals score zero. "
        "Unjudged rows are excluded from the accuracy denominator; "
        "report coverage. Legacy runs and the LLM-only baseline "
        "are excluded."
    )

    (RESULTS / "summary.md").write_text(
        "\n".join(lines + details) + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))

def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("retrieval", "generate", "judge", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--limit", type=int, default=None, help="only the first N questions")
        if name in ("generate", "judge"):
            sp.add_argument("--tag", required=True, help="results file name, e.g. qwen3b")
        if name == "generate":
            sp.add_argument("--systems", default="rag,norag")
            sp.add_argument("-k", type=int, default=config.TOP_K)
            sp.add_argument("--mode", default=config.RETRIEVAL_MODE)

        if name == "report":
            sp.add_argument(
                "--tag",
                action="append",
                help="include only this result tag (repeatable)",
            )

        if name == "judge":
            sp.add_argument("--force", action="store_true", help="re-grade already judged rows")
    args = p.parse_args()
    {"retrieval": cmd_retrieval, "generate": cmd_generate, "judge": cmd_judge, "report": cmd_report}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
