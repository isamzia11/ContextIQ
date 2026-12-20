# Three-minute TA demo

Run from the project folder with the venv active and the five PDFs in `data/`.

**0:00 – 0:20 · What it is**
"A local RAG assistant over the five Week 6 decks. It parses the PDFs, makes 113 chunks of 150 words, ranks
them with BM25 and LSA vectors fused by RRF, and answers with a cited extract or abstains. day5.pdf is staff only."

**0:20 – 0:50 · A normal question with a citation**
```bash
python rag.py "Why is a cross-encoder reranker only used on a shortlist?"
```
Point at `[S2] day2.pdf p.6`, open day2 p.6 ("Reranking … Rerank 100 candidates: 100 model calls"). Note that
`[S1]` is day3 p.11, which quotes the question in code: "that is my triage row".

**0:50 – 1:10 · Abstention**
```bash
python rag.py "What is the parking fee at the Lahore office?"
```
Prints exactly `The provided documents don't state this.`

**1:10 – 1:40 · Student vs staff**
```bash
python rag.py "How many golden questions does the capstone project require?"
python rag.py --scope staff "How many golden questions does the capstone project require?"
```
The student abstains; staff get `day5.pdf p.2`. "The filter runs before ranking, so a restricted chunk never
gets a rank. The cache key includes scope and index version."

**1:40 – 2:20 · Evaluation**
```bash
python eval.py
```
"BM25 baseline Recall@5 1.0, MRR 0.907; hybrid 0.929; vector 1.0. 3/4 abstentions; q18 sounds answerable
and slips through."

**2:20 – 2:50 · Tests**
```bash
python -m pytest -q
```
"42 passed. When I replaced the filter with `np.ones`, 10 tests failed, including both student-isolation tests."

## Likely TA questions

| Question | Answer |
|---|---|
| Which change moved your numbers most, and which did not help? | min_coverage 0.8 moved most: abstention 3/4 → 4/4 but only 6/14 answerable questions answered, so not kept. CHUNK_WORDS 80 made every mode slightly worse (hybrid MRR 0.929 → 0.907; BM25 lost q03 from the top 5). |
| What happens if a student asks about a staff-only file? | day5 chunks are removed before ranking, so retrieval only sees day1–4; coverage is low, so it abstains. Tests `test_student_cannot_retrieve_staff_file` and `test_student_gets_abstention_for_staff_only_answer`. |
| Show one question where the correct page was not ranked first. | `python triage.py bm25`: q03 rank 5 (hybrid rank 2), beaten by day3 p.11, which quotes the question in a code listing. |
| For what kind of question is this the wrong tool? | Aggregations over structured data (use SQL) and live data (call an API); also corpus-wide summaries. |
| Why 113 and not 114 on a new pypdf? | pypdf 7.3+ splits letter-spaced headings, so day3 p.7 grows from 408 to 423 words and gets a 4th chunk. Pinned 7.2.0. |
| Why RRF and not adding scores? | BM25 scores are unbounded and cosine is between −1 and 1; ranks are comparable, scores are not. |
| Is the vector side a neural embedding? | No. LSA: TF-IDF then TruncatedSVD to 64 dimensions, normalised, fitted on this corpus. |
