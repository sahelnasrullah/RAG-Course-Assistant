# RAG Course Assistant — DV2658

A retrieval-augmented question-answering assistant for English BTH course syllabi and study regulations. The project compares Qwen2.5 models with and without retrieved document context. No fine-tuning or training is required.

## Architecture

```text
8 PDF snapshots → PyMuPDF extraction → section-aware chunks (150)
                     → E5 embeddings / ChromaDB + BM25
Question → dense + BM25 reciprocal rank fusion → top-4 passages
         → Qwen2.5 instruction model → answer, citation or refusal
Baseline: same generation model, without retrieval
```

- Course-aware chunk prefixes include course code, official name and section. Table cells are labeled with column headers; long sections use 1200-character chunks with 200-character overlap.
- Embeddings: `intfloat/e5-base-v2`; ChromaDB cosine similarity; BM25 lexical retrieval; reciprocal rank fusion (hybrid).
- Generation: context-only prompt, complete citation headers, explicit refusal when evidence is unavailable. HF greedy decoding or Ollama temperature zero, maximum 300 generated tokens; Ollama context 4096.
- Citations are model-generated, distinct from the CLI's printed retrieval sources.

## Fixed data and evaluation

Six syllabi (DV2658, DV2618, DV2646, MS1415, MS2506, PA2595) and two regulations are bundled in `data/`. See [sources and versions](data/SOURCES.md). MS1415 is a future-effective revision; results apply to the archived snapshots, not necessarily current regulations.

`eval/questions.json`: 81 questions (72 answerable, 9 unanswerable): 26 single-fact, 15 table, 8 course-specific, 23 rule, 9 unanswerable. Answerable items have reference answers, key facts and gold document/section. The [dataset and extraction review](eval/DATASET_REVIEW.md) documents the AI-assisted source audit and limitations. Independent human question verification is not established by this audit. Preserve the frozen benchmark when reproducing these results.

## Quick start

### Google Colab

Open [notebooks/colab_demo.ipynb](notebooks/colab_demo.ipynb) in Google Colab (T4 GPU recommended; CPU fallback). It pins experiment snapshot `636206f1f843a92d488be70339f7adc8f3a1b7ae`, installs project dependencies without replacing Colab's PyTorch, builds the index, runs retrieval and live generation, performs a small HF 1.5B evaluation, reproduces the full archived Ollama tables, and runs tests. Optional full Ollama reproduction is disabled by default. The live HF demonstration is not the reported quantized experiment. No A100 or API key is required for the default path. A fresh Colab execution must be verified separately.

### Local Windows CMD (Python 3.11)

```cmd
 git clone https://github.com/sahelnasrullah/RAG-Course-Assistant.git
 cd RAG-Course-Assistant
 git checkout 636206f1f843a92d488be70339f7adc8f3a1b7ae
 py -3.11 -m venv .venv
 .venv\Scripts\activate.bat
 python -m pip install --upgrade pip
 python -c "from pathlib import Path; p=Path('requirements.txt'); Path('.venv/requirements-local.txt').write_text(p.read_text(encoding='utf-8').replace('numpy==2.5.5', 'numpy==2.4.6'), encoding='utf-8')"
 python -m pip install -r .venv\requirements-local.txt
 python -m pip install -e . --no-deps
 rag ingest
 python -m pytest -q
```

The original NumPy 2.5.5 pin is not compatible with Python 3.11; the local requirements copy uses 2.4.6. For other Python versions, check compatibility. The local experiments used CPU PyTorch for embeddings and Ollama for GPU generation. Install [Ollama](https://ollama.com/) separately and start its local server (`ollama serve`); a portable installation was used on Windows.

```cmd
set "RAG_LLM_BACKEND=ollama"
set "RAG_LLM_MODEL=qwen2.5:3b"
set "RAG_OLLAMA_URL=http://127.0.0.1:11434"
set "RAG_TOP_K=4"
set "RAG_RETRIEVAL_MODE=hybrid"
set "RAG_MAX_NEW_TOKENS=300"
ollama pull qwen2.5:3b
rag search "How many credits is the assignment in DV2658 worth?"
rag ask "How many credits is the assignment in DV2658 worth?"
rag ask --no-rag "How many credits is the assignment in DV2658 worth?"
rag ask "In which room is DV2658 taught?"
```

## Reproduction

Final experiment hardware: RTX 3070 (8 GB VRAM), Ryzen 7 3700X, 32 GB RAM, Windows, Python 3.11, Ollama 0.40.21. Models: quantized Qwen2.5 1.5B, 3B and 7B; Qwen2.5-14B judge (CPU/GPU offloading). The recorded 3B quantization is Q4_K_M; the other runs used default quantized Ollama tags and Q4-family run names. Exact quantization metadata for the other three models should be checked against the installed manifests. Verify exact quantization and model IDs with `ollama show` and `ollama list` for reproduction. Judge options: temperature 0, 500 max output tokens, 4096 context. A 14B judge requires more memory than the 8 GB GPU alone can provide.

Run the commands below with an active environment and a running Ollama server. Use fresh tags for new experiments to avoid mixing old and new results.

```cmd
python eval/run_eval.py retrieval
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull qwen2.5:14b
set "RAG_LLM_MODEL=qwen2.5:1.5b"
python eval/run_eval.py generate --tag reproduction_1_5b
ollama stop qwen2.5:1.5b
set "RAG_LLM_MODEL=qwen2.5:3b"
python eval/run_eval.py generate --tag reproduction_3b
ollama stop qwen2.5:3b
set "RAG_LLM_MODEL=qwen2.5:7b"
python eval/run_eval.py generate --tag reproduction_7b
ollama stop qwen2.5:7b
set "RAG_JUDGE_BACKEND=ollama"
set "RAG_JUDGE_MODEL=qwen2.5:14b"
python eval/run_eval.py judge --tag reproduction_1_5b
python eval/run_eval.py judge --tag reproduction_3b
python eval/run_eval.py judge --tag reproduction_7b
python eval/run_eval.py report --tag reproduction_1_5b --tag reproduction_3b --tag reproduction_7b
```

The generator also supports Hugging Face (`RAG_LLM_BACKEND=hf` with an HF model ID). The judge supports `ollama`, `hf` and `gemini` (the last requires a private API key). For HF judge device mapping, install `accelerate`; a BF16 14B model requires substantially more memory. Do not commit keys or `.env` files.

## Archived results (9 December 2026)

486 generated answers and 486 judge evaluations, plus 216 answerable RAG citation scores. All three experiments use the same 81 questions and document collection. Rebuild the combined report without model inference:

```cmd
python eval/run_eval.py report --tag rtx3070_q4_1_5b_v1 --tag rtx3070_q4_3b_v1 --tag rtx3070_q4_7b_v1
```

[Retrieval report](eval/results/retrieval.md) · [Full generation report](eval/results/summary.md) · [1.5B raw results](eval/results/rtx3070_q4_1_5b_v1.jsonl) · [3B raw results](eval/results/rtx3070_q4_3b_v1.jsonl) · [7B raw results](eval/results/rtx3070_q4_7b_v1.jsonl)

| Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Course confusion |
|---|---:|---:|---:|---:|---:|
| Dense | .58 | .81 | .92 | .72 | 15/49 |
| BM25 | .75 | .90 | .93 | .82 | 1/49 |
| Hybrid | .74 | .94 | .97 | .84 | 7/49 |

| Model | Auto correctness RAG / baseline (72) | Judge correctness RAG / baseline (81) | RAG faithfulness (81) | RAG correct refusal (9) | RAG false refusal (72) | Strict citation accuracy (72) |
|---|---|---|---|---|---|---|
| 1.5B | 62/72 / 7/72 | 64/81 / 10/81 | 60/81 | 3/9 | 0/72 | 0/72 |
| 3B | 61/72 / 5/72 | 72/81 / 26/81 | 69/81 | 9/9 | 4/72 | 0/72 |
| 7B | 64/72 / 12/72 | 75/81 / 18/81 | 75/81 | 9/9 | 5/72 | 20/72 |

### Metrics and limitations

- Hit@K and MRR@10 use the first matching gold document/section; they are section-level proxies, not guarantees of sufficient evidence. Course confusion is wrong-course top-1 results divided by all 49 answerable syllabus questions; non-syllabus and empty results are separate.
- Auto correctness uses all required key-fact groups for answerable questions; refusal is phrase-based for unanswerable questions. False refusal measures refusals on answerable items. Per-type reports include coverage.
- Judge correctness compares the answer to its reference; faithfulness checks retrieved context for RAG (refusals count as faithful). Citation match requires exact retrieved headers and at least one gold document/section match. Citation accuracy additionally grades correctness and support using only the cited passages. Missing or invalid citations score zero. Coverage is complete for the archived experiments.
- Hybrid retrieved the gold section in the top four for 68/72 answerable questions; `dl03`, `ml02`, `cs01`, `cs02` were missed. Wrong-course table interpretation (`ai04`) and generation errors despite correct evidence (`dv04`) also occurred. `ma06` illustrates context split across sections. The two smaller models failed the strict citation format on every answerable RAG answer; 7B matched 23/72 and achieved support score 20/72.
- Keyword matching can accept misleading numeric substrings or reject paraphrases. The 14B judge sometimes accepts answerable-question refusals or unsupported details. Thus judge scores are not ground-truth human accuracy. The dataset includes ambiguous questions, old regulations and a future-effective syllabus. Human verification should be reported only when actually completed. Results reflect this small fixed collection and quantized configurations; do not compare directly with older CPU experiments on a different benchmark.

## Tests and repository layout

`python -m pytest -q` — 79 passed in the integrated Windows environment. A fresh Colab test run is a separate verification step.

```text
data/                 PDF snapshots and source manifest
src/rag/              configuration, extraction, retrieval, generation, evaluation, CLI
eval/questions.json   frozen benchmark
eval/DATASET_REVIEW.md source audit and known limitations
eval/run_eval.py      retrieval, generation, judge and reporting runner
eval/results/        raw results and reports
notebooks/           executable Colab notebook
tests/               automated tests
```
