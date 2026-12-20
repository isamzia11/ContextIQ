# Experiments

All numbers come from `python eval.py` runs on 2026-12-20 (raw output in
[../outputs/evaluation_runs.md](../outputs/evaluation_runs.md)). Each experiment changed **one** constant in
`rag.py`, then the file was restored before the next run.

Metrics: **Recall@5** (share of answer pages in the top 5), **MRR** (mean 1/rank of the first answer page),
**Abstained correctly** (unanswerable questions refused), **Answered when answerable** (answerable questions
*not* refused; an extra metric added because of Experiment 2).

## Baselines

| Golden set | Mode | Recall@5 | MRR | Abstained | Answered |
|---|---|---|---|---|---|
| 13 starter questions | BM25 | 1.000 | 0.870 | 3/3 | 10/10 |
| 13 starter questions | Vector | 1.000 | 1.000 | 3/3 | 10/10 |
| 13 starter questions | Hybrid | 1.000 | 0.900 | 3/3 | 10/10 |
| 18 questions | BM25 | 1.000 | 0.907 | 3/4 | 14/14 |
| 18 questions | Vector | 1.000 | 1.000 | 3/4 | 14/14 |
| 18 questions | Hybrid | 1.000 | 0.929 | 3/4 | 14/14 |

All three retrievers put every answer page in the top 5. They differ only in *order*: BM25 places q03 at
rank 5 and q08 at rank 2; hybrid improves q03 to rank 2. The missed abstention is q18, a question that sounds
answerable (coverage 0.67 on day4 p.8).

## Experiment 1: CHUNK_WORDS 150 → 80

| Mode | Recall@5 | MRR | Abstained | Answered | vs baseline |
|---|---|---|---|---|---|
| BM25 | 0.929 | 0.893 | 3/4 | 14/14 | worse (q03 out of top 5, rank 10) |
| Vector | 1.000 | 0.911 | 3/4 | 14/14 | worse |
| Hybrid | 1.000 | 0.907 | 3/4 | 14/14 | worse |

214 chunks instead of 113. Smaller chunks thin out each slide's vocabulary, so both the TF-IDF/LSA vectors
and BM25 lose signal. **Rejected.**

## Experiment 2: MIN_COVERAGE 0.5 → 0.8

| Mode | Recall@5 | MRR | Abstained | Answered | vs baseline |
|---|---|---|---|---|---|
| BM25 | 1.000 | 0.907 | **4/4** | **6/14** | abstention fixed, 8 answerable refused |
| Vector | 1.000 | 1.000 | **4/4** | **5/14** | abstention fixed, 9 answerable refused |
| Hybrid | 1.000 | 0.929 | **4/4** | **6/14** | abstention fixed, 8 answerable refused |

Retrieval metrics cannot move because the threshold acts after retrieval. The starter metrics alone make
this look like a pure win (3/4 → 4/4). Counting refused answerable questions shows the real cost.
**Rejected.**

## Observations

1. On this corpus and golden set, vector (LSA) is best on MRR; hybrid is between BM25 and vector.
2. The slide decks contain *hands-on* pages with golden-set code that quotes questions verbatim (day3 p.11),
   and an answer key (day3 p.4) that answers several questions but is not a labelled page. Both distort BM25 rank.
3. Word-overlap abstention cannot separate "topic mentioned" from "fact stated" (q18).
4. One-at-a-time changes plus an extra metric caught a trade-off the original metrics would have hidden.

## Limitations

- 14 answerable questions: one question moving one rank changes MRR by up to 0.036. Differences under ~0.07 are not significant.
- Golden labels list one page per question even where another page also answers it (q03, q08).
- Metrics are page-level, and extractive answers are not scored for faithfulness.

## Final configuration

`CHUNK_WORDS=150, OVERLAP=20, LSA_DIMENSIONS=64, MIN_COVERAGE=0.5, RRF k=60`, default mode **hybrid**. This
is the starter configuration, which neither experiment beat. Hybrid stays the default over vector because the
gap is two rank-2 questions and BM25 is what protects exact identifiers.
