# Sources of the documents in `data/`

All documents are public, English versions published by Blekinge Institute of Technology (BTH).
Course syllabi are available to anyone at the BTH course catalogue:
<https://www.bth.se/english/education/courses-and-course-packages?query=*>

The syllabi and rules change over time, so every document is listed with its own version and the
date we collected it. The index and all evaluation results refer to exactly these versions.

## Course syllabi

| File | Course | Syllabus version | Registration no. | Applies from | Approved | Collected |
|---|---|---|---|---|---|---|
| `DV2658_syllabus.pdf` | DV2658 Generative Artificial Intelligence (6 credits) | Revision 1 | BTH-4.1.14-0213-2025 | 2025-02-28 | 2025-02-27 | 2026-11-25 (file date) |
| `DV2618 - Applied Artificial Intelligence - Blekinge Institute of Technology.pdf` | DV2618 Applied Artificial Intelligence (7.5 credits) | Revision 2 | BTH-4.1.14-309-2022 | 2022-03-01 | 2022-02-01 | 2026-12-01 |
| `DV2646 - Deep Machine Learning - Blekinge Institute of Technology.pdf` | DV2646 Deep Machine Learning (6 credits) | Revision 2 | BTH-4.1.14-0598-2025 | 2025-08-22 | 2025-08-22 | 2026-12-01 |
| `MS1415 - Robust Methods - Blekinge Institute of Technology.pdf` | MS1415 Robust Methods (6 credits) | Revision 3 | BTH-4.1.14-0624-2026 | 2027-01-18 | 2026-10-20 | 2026-12-01 |
| `MS2506 - Bayesian Statistics - Blekinge Institute of Technology.pdf` | MS2506 Bayesian Statistics (6 credits) | Revision 2 | BTH-4.1.14-0215-2025 | 2025-03-05 | 2025-03-05 | 2026-12-01 |
| `PA2595 - Machine Learning Engineering - Blekinge Institute of Technology.pdf` | PA2595 Machine Learning Engineering (6 credits) | Revision 2 | BTH-4.1.14-1190-2024 | 2024-11-01 | 2024-11-01 | 2026-12-01 |

The five syllabi named `... - Blekinge Institute of Technology.pdf` were printed to PDF from the
course page in the browser, on 2026-12-01 (the print date is in the PDF metadata). The MS1415
syllabus is a revision that applies from a date in the future (2027-01-18).

## Regulations

| File | Document | Version | Registration no. | Source |
|---|---|---|---|---|
| `BTH_Study_administrative_rules.pdf` | Study administrative rules for preparatory education and first- and second-cycle education (English translation) | Decided 2022-01-24 (R 009/22) | BTH-1.2.2-0025-2022 | <https://www.bth.se/download/18.7a47adda195b297cd34f318/1743070838602/Studieadministrativa-regler_per_220124_en.pdf> |
| `BTH_Modes_of_Assessment.pdf` | Modes of Assessment and Assessed Components at BTH (rule) | Decided 2021-12-06 (D368/21), applies from 2022-01-01 | BTH-4.6.4.1-0876-2021 | <https://www.bth.se/download/18.7a47adda195b297cd34f23c/1743070580999/Modes_of_Assessment_and_Assessed_Components_at_BTH.pdf> |

Both regulations were collected on 2026-11-26 (file date). They are from 2022, so newer versions
may exist at bth.se.

## Notes

- Only public documents are stored in this repository. Non-public course material (course PMs,
  assignment descriptions) is not included.
- To add a document, put the PDF in `data/`, add a row here, and run `rag ingest`.
- The "collected" dates for the first three files are taken from the file modification date.

## Public course catalogue entries (located during final review, 2026-12-09)

These are public BTH entry pages, not necessarily the exact historical download URLs. The archived PDF files and registration/version identifiers above are authoritative for the experiments. The web-printed PDFs contain truncated syllabus URLs; exact original URLs could not be established for all six documents. Current web pages may describe newer course occasions or revisions.

| Course code | Public BTH catalogue page |
|---|---|
| DV2658 | <https://www.bth.se/english/education/courses-and-course-packages/generative-artificial-intelligence-6-credits?occasion=457f98ea-dcfa-11f0-9c75-3eadee7541a5> |
| DV2618 | <https://www.bth.se/english/education/courses-and-course-packages/applied-artificial-intelligence-75-credits?occasion=664e5321-9eb9-11ec-b670-a9e8b254406a> |
| DV2646 | <https://www.bth.se/english/education/courses-and-course-packages/deep-machine-learning-6-credits?occasion=31474e78-6c43-11ef-8528-b9857ed1423e> |
| MS1415 | <https://www.bth.se/english/education/courses-and-course-packages/robust-methods-6-credits> |
| MS2506 | <https://www.bth.se/english/education/courses-and-course-packages/bayesian-statistics-6-credits?occasion=010bb4c9-6c37-11ef-8528-b9857ed1423e> |
| PA2595 | <https://www.bth.se/english/education/courses-and-course-packages/machine-learning-engineering-6-credits?occasion=a2a3dda0-6ace-11ef-8528-b9857ed1423e> |

See [the dataset and extraction review](../eval/DATASET_REVIEW.md) for source checks and remaining verification limitations.

Two direct syllabus link targets located on the public catalogue (not verified as the original collected versions):

- DV2618: <https://bth.azure-api.net/lindplan/courseplanbycode?code=BNMLM&lang=en&semester=20262>
- DV2646: <https://bth.azure-api.net/lindplan/courseplanbycode?code=BE4CU&lang=en&semester=20271>

The link targets were not retrievable during this review; version matching is unconfirmed.
