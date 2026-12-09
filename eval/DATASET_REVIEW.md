# Dataset and extraction review — frozen RTX 3070 benchmark

Experiment snapshot: `636206f1f843a92d488be70339f7adc8f3a1b7ae`. This is an AI-assisted source review, not independent human verification. No questions, labels or scores were changed. Human reviewer identity fields remain unchanged.

## Structural checks

- 81 unique IDs: 72 answerable and 9 unanswerable; all answerable records have gold document/section and key facts; all gold document IDs resolve to bundled PDFs.
- Categories: 26 single_fact, 15 table, 8 course_specific, 23 rule, 9 unanswerable.
- 30 new records have `written_by: AI draft` and `checked_by: null`. The earlier 51 have no such fields. Do not claim independent question verification without actual reviewer confirmation.
- Repository-format SHA-256: `b37abacab2a36a1e1176b3f37a92eaef93645055e23e75011e2b25a09d561cf9`; Windows CRLF SHA-256: `54c7e096957b948e942164aa5fd6c08a796b97e405e25e8b01e08956008d1541` (same JSON content).

## Source review of the 30 additional questions

All 27 answerable additions have reference facts supported by the archived PDFs. For the three unanswerable additions, the named syllabus does not provide the requested information; this conclusion is scoped to the fixed PDF collection, not current web pages. Page references below provide evidence for follow-up human verification.

| ID | Reference answer | PDF/course | Page | Review |
|---|---|---|---|---|
| ai01 | 7.5 credits. | DV2618 | 1 | Supported by source |
| dl01 | The completed course Machine Learning (6 credits) and English 6. | DV2646 | 1 | Supported by source |
| rm01 | A completed course in Mathematical Statistics, 6 credits. | MS1415 | 1 | Supported by source |
| bs01 | 5 completed credits (plus English 6). | MS2506 | 1 | Supported by source |
| ml01 | A minimum of 2 years of professional experience. | PA2595 | 1 | Supported by source |
| ai02 | DV2557. | DV2618 | 2 | Supported by source |
| rm02 | 2027-01-18. | MS1415 | 1 | Supported by source |
| dl02 | BTH-4.1.14-0598-2025. | DV2646 | 1 | Supported by source |
| bs02 | Bayesian Data Analysis, 3rd edition (Gelman et al.). | MS2506 | 2 | Supported by source |
| ai05 | Artificial Intelligence: A Guide to Intelligent Systems (3rd edition) by Michael Negnevitsky. | DV2618 | 2 | Supported by source |
| ai03 | 1.5 credits. | DV2618 | 2 | Supported by source |
| ai04 | A-F. | DV2618 | 2 | Supported by source |
| dl03 | Three: Written Assignment 1, Written Assignment 2 and Project. | DV2646 | 2 | Supported by source |
| dl04 | The Project (module 2626, 4 credits). | DV2646 | 2 | Supported by source |
| rm03 | 1.5 credits, graded G-U. | MS1415 | 2 | Supported by source |
| rm04 | The Written examination (4.5 credits). | MS1415 | 2 | Supported by source |
| bs03 | 2520. | MS2506 | 2 | Supported by source |
| ml02 | 1.5 credits. | PA2595 | 1–2 | Supported by source |
| ml03 | 0.5 credits, graded G-U. | PA2595 | 1–2 | Supported by source |
| cs01 | 4 credits. | DV2646 | 2 | Supported by source |
| cs02 | 2 credits. | MS2506 | 2 | Supported by source |
| cs03 | First-cycle. | MS1415 | 1 | Supported by source |
| cs04 | Second-cycle. | PA2595 | 1 | Supported by source |
| cs05 | Department of Mathematics and Natural Science. | MS2506 | 1 | Supported by source |
| cs06 | Department of Software Engineering. | PA2595 | 1 | Supported by source |
| cs07 | 4.5 credits. | MS1415 | 2 | Supported by source |
| cs08 | On 2023-05-23 by the Dean. | DV2646 | 1 | Supported by source |
| na07 | Not stated in the documents. | DV2646 | 1–2 | Not stated in named syllabus |
| na08 | Not stated in the documents. | PA2595 | 1–2 | Not stated in named syllabus |
| na09 | Not stated in the documents. | MS1415 | 1–2 | Not stated in named syllabus |

## Representative extraction checks

Compared the original PDF table rows with the actual retrieved context in the archived 7B JSONL. The checked rows retain module names, credit values and grading scales; AF/GU in the web-printed PDFs are normalized to A-F/G-U. These checks are a sample, not a claim that every chunk is error-free.

| PDF | Original evidence | Extracted evidence (question) |
|---|---|---|
| DV2658 p.2 | Assignment 2510: 3 credits A-F; Project 2520: 3 credits G-U | Both rows correctly labeled (dv04) |
| DV2618 p.2 | Written assignment 2: 2 credits AF | Grade A-F correctly preserved (ai04) |
| DV2646 p.2 | Project 2626: 4 credits AF | Grade A-F and credits preserved (dl04) |
| MS1415 p.2 | Written examination 4.5 credits AF; Laboratory 1.5 credits GU | Both rows and final-grade footnote preserved (rm03) |
| MS2506 p.2 | Project 2520: 2 credits GU | Both module code and credits preserved (bs03) |
| PA2595 pp.1–2 | Seminar 1.5 credits; Presentation 0.5 credits GU | Labeled table rows preserved (ml03; merged section begins on p.1) |

## Known limitations and examples

- dv01 asks how many assignments the course has. The reference counts the named Assignment module only; the 7B answer counts two assessed components (Assignment and Course Project). Clarify the question in a future benchmark rather than silently modifying this run.
- na06 is not a named textbook question with an explicit refusal reference: the syllabus instead describes online materials. This may affect refusal interpretation.
- ma06: the introductory sentence is extracted into the Workshop chunk while the list (Defence, Method, Theory) appears in subsequent sections. This is a chunk-boundary/context-selection issue rather than a corrupted table.
- ai04: correct course grading table is at rank 2, wrong-course grading table at rank 1; incorrect G-U is a course-confusion/generation example.
- dl03, ml02, cs01, cs02: gold sections outside hybrid top four.
- Judge correctness may reward false refusals on answerable questions. Keyword matching can mis-score valid paraphrases or misleading extra facts; for example bs01 accepts the substring `5 completed credits` inside `7.5 completed credits`.
- Some exact historical download URLs and original collection dates cannot be recovered from the printed PDFs. The source manifest records the known version identifiers, collection-date evidence and rediscovered public catalogue pages. Do not imply those new links were the original downloads.
- Independent human question verification and independent answer rating are separate tasks. This source review assists the former but does not replace a human checker.
