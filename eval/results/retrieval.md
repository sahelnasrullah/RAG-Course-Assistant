# Retrieval results

72 answerable questions, 150 chunks, embedding model `intfloat/e5-base-v2`.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Course confusion | Non-syllabus top-1 | No result |
|---|---|---|---|---|---|---|---|
| dense | 0.58 | 0.81 | 0.92 | 0.72 | 31% (15/49) | 0% (0/49) | 0% (0/49) |
| bm25 | 0.75 | 0.90 | 0.93 | 0.82 | 2% (1/49) | 10% (5/49) | 0% (0/49) |
| hybrid | 0.74 | 0.94 | 0.97 | 0.84 | 14% (7/49) | 2% (1/49) | 0% (0/49) |

Course confusion: wrong-course top-1 results divided by all answerable syllabus questions. Non-syllabus and empty top-1 results are reported separately.

Questions whose gold chunk is not in the top 4:

- dense: dv01 (rank 6), dv12 (rank 9), dv15 (rank 5), dv21 (rank 6), dv22 (rank 8), bs02 (rank 8), dl03 (rank 6), cs02 (rank 5)
- bm25: dv01 (rank 5), sr03 (rank 8), dl03 (rank >10), ml02 (rank 9), cs01 (rank >10), cs02 (rank >10)
- hybrid: dl03 (rank 10), ml02 (rank 5), cs01 (rank 5), cs02 (rank 10)
