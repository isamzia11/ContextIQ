# Notes: Building a Document-Grounded RAG Assistant

Name: Isam Zia · Roll no: TRN-2026-000346 · Date: 2026-12-20

Environment for every number below: macOS, Python 3.11.18, pypdf 7.2.0, rank-bm25 0.2.2,
scikit-learn 1.9.1, numpy 2.4.6. Raw terminal output: [outputs/evaluation_runs.md](outputs/evaluation_runs.md)
and [outputs/part_c_runs.md](outputs/part_c_runs.md).

The starter code from the assignment brief was used as the base. `rag.py` was rewritten in a more
readable style (named functions instead of lambdas and one-liners). Before relying on it I checked that it
gives identical chunks, rankings and answers to the verbatim starter code on 72 query/scope/mode
combinations, and identical `eval.py` output.

---

# Part A — Ingest and Chunk

## A.1 Chunk count

```text
$ python -c "import rag; print(len(rag.CHUNKS))"
113
```

**113 chunks** from 47 pages (day1 10, day2 10, day3 12, day4 8, day5 7; 0 empty pages), which matches the brief.

**Discrepancy found and resolved.** The first run with the newest pypdf (7.4.2) gave **114**. I did not
touch the chunking code. Instead I counted words per page under several pypdf versions:

| pypdf | 3.17.4 | 4.3.1 | 5.1.0 | 6.0.0 | 6.4.0 | 6.8.0 | 7.0.0 | 7.2.0 | 7.3.0 – 7.4.2 |
|---|---|---|---|---|---|---|---|---|---|
| chunks | 110 | 110 | 113 | 113 | 113 | 114 | 113 | 113 | 114 |

The extra chunk is **day3.pdf page 7**. pypdf 7.2.0 extracts 408 words from it, pypdf 7.3+ extracts 423.
With a 130-word step a page needs more than 410 words to get a 4th chunk, so 423 words gives 4 chunks and
408 gives 3. The extra 15 "words" are letter-spaced slide headings split into single characters:
`PHASE` becomes `P H A S E` and `09:10–10:45` becomes `0 9 : 1 0 – 1 0 : 4 5`. That is a parser change, not a
chunking change, so `requirements.txt` pins **pypdf==7.2.0** (the brief's expected 113, and cleaner text).

## A.2 Hand calculations (L = 3,000 words, o = 20)

Formula from day1.pdf p.5: n = ⌈(L − o) / (s − o)⌉ and stored ≈ L + (n − 1)·o.

**Case 1: s = 150**
- n = ⌈(3000 − 20) / (150 − 20)⌉ = ⌈2980 / 130⌉ = ⌈22.92⌉ = **23 chunks**
- stored ≈ 3000 + (23 − 1) × 20 = 3000 + 440 = **3,440 words**
- overhead = 440 / 3000 = **14.7 %** duplicated words

**Case 2: s = 300**
- n = ⌈(3000 − 20) / (300 − 20)⌉ = ⌈2980 / 280⌉ = ⌈10.64⌉ = **11 chunks**
- stored ≈ 3000 + (11 − 1) × 20 = 3000 + 200 = **3,200 words**
- overhead = 200 / 3000 = **6.7 %**

Doubling the chunk size halves the number of overlaps, so the duplication roughly halves too.

**Measured (not estimated).** I ran `create_chunks()` on a synthetic 3,000-word page:

```text
s=150 -> 23 chunks (formula 23), 3440 words stored
s=300 -> 11 chunks (formula 11), 3200 words stored
```

The implementation agrees exactly with the formula.

**Bonus: CHUNK_WORDS = 60.** The real corpus gave **309 chunks**. Treating all 12,247 words as one
document, the formula predicts ⌈(12247 − 20) / 40⌉ = 306. Applying the formula to each of the 47 pages and
adding up gives exactly 309. The difference is because chunks never cross page boundaries: every page rounds
up on its own and pays its own overlap.

## A.3 Two parsing defects on day2.pdf page 3

```text
$ python -c "from pypdf import PdfReader; print(PdfReader('data/day2.pdf').pages[2].extract_text()[:700])"
Vector indexes and ANN
Exact (brute-force) search compares the query with every vector. With 1,000,000 chunks of 768
dimensions that is about 768 million multiply-adds per query. Approximate nearest neighbour ANN
indexes trade a little recall for a large speed-up by searching only a promising region.
HNSW · layered graph
Long jumps on sparse top layers, fine steps below.
IVF · partition into clusters
query
Search only the nearest cluster(s), not all vectors.
Figure 2.3  Two ANN ideas. Both skip most comparisons. The price: the true nearest neighbour is occasionally
missed. Tuning knobs (how many clusters or graph neighbours to visit) move you along the speed ↔ recall curve.
Keyword search
```

I rendered the page as an image and compared it with the text.

| # | What the PDF shows | What pypdf extracted | What was lost |
|---|---|---|---|
| 1 | "Approximate nearest neighbour **(ANN)**" and "**Figure 2.3 — Two ANN ideas.**" | `neighbour \ue081ANN\ue082` and `Figure 2.3 \ue08b Two ANN ideas` (seen with `repr()`; they print as blanks) | The brackets and the em dash came out as Unicode private-use characters. They look like spaces, are not real symbols, and are dropped by the tokenizer. The same font problem continues further down the page: `IDF = 2.0, k₁ = 1.2` becomes `IDF  2.0, k₁  1.2`, and the RRF table `1/62 + 1/61 = 0.03252` becomes `1/62  1/61  0.03252`. The `=` and `+` signs that make the formulas readable are gone. |
| 2 | Figure 2.3: two drawn diagrams (an HNSW layered graph with arrows, and IVF clusters with a red "query" circle) | `HNSW · layered graph Long jumps on sparse top layers, fine steps below. IVF · partition into clusters query Search only the nearest cluster(s)…` | The diagrams are flattened into loose labels. The word `query` is a diagram label with no context, and the arrows, layers and clusters (the actual explanation) are lost completely. |

## A.4 One chunk record

```text
$ python -c "import rag; print(rag.CHUNKS[10])"
{'chunk_id': 'day1.pdf#p5-c1', 'text': "INDEXING · offline · repeated when documents change Load PDF, DOCX, HTML Parse text, tables, OCR Clean headers, footers Chunk size, overlap Attach metadata source, page, date Represent \ue1d7 Phase 2 The index stores each chunk's text, its searchable representation and its metadata. Where parsing silently breaks Two columns read across, lines interleave Tables flattened, cells lose headers Scanned pages no text layer \ue1d7 OCR needed Headers / footers repeat on every chunk as noise Figure 1.2 \ue08b The ingestion pipeline and its failure points. “Representˮ (embeddings, keyword index) is opened in Phase 2. EXERCISE · 10 MIN Run plain text extraction on the scanned page and the two-column page from the practice corpus. Students read the raw output and list every defect they see. Rule for the weekend: always read your parsed text before you chunk it. Chunking (keeps the current plan) Chunks are smaller pieces that let retrieval", 'source': 'day1.pdf', 'page': 5, 'access': ['student']}
```

| Field | Value | Meaning |
|---|---|---|
| `chunk_id` | `day1.pdf#p5-c1` | Unique, readable ID: file, page 5, first chunk on that page. Used for debugging and citations. |
| `text` | 150 words starting "INDEXING · offline…" | The words that BM25 and LSA search and that the answer quotes. (`\ue1d7` is another lost arrow "→".) |
| `source` | `day1.pdf` | File it came from, shown in the citation `[S1] day1.pdf p.5`. |
| `page` | `5` | One-based PDF page number (what a PDF viewer shows), so the citation can be checked by hand. |
| `access` | `['student']` | Roles allowed to retrieve it. The permission filter compares this with the user's scope *before* ranking. |

## A.5 Decision record: chunk size and overlap

| Field | Entry |
|---|---|
| Decision | Fixed word windows: **150 words, 20-word overlap**, never crossing a page boundary. |
| Context | 47 slide-style pages, about 261 words per page on average (12,247 words in total). Pages mix headings, short bullet points, tables, formulas and code listings. Many answers sit in one table or paragraph of 30–80 words. One page is one slide, so page-bounded chunks keep citations exact. |
| Options | 80 / 20 (more focused), **150 / 20 (chosen)**, 300 / 20 (about one whole page per chunk, 6.7 % duplication). |
| Evidence | Part B, 18 questions. **150 words:** hybrid Recall@5 1.000, MRR 0.929; BM25 1.000 / 0.907. **80 words (Experiment 1):** hybrid Recall@5 1.000, MRR 0.907; BM25 dropped to 0.929 / 0.893 (q03 fell from rank 5 to rank 10). Smaller chunks did not help and hurt BM25. |
| Trade-off | Each chunk mixes several slide sections, so the 25-word extract sometimes quotes a neighbouring idea. About 14.7 % of stored words are duplicates (A.2). A 150-word chunk is roughly 200 tokens, which is cheap. |
| Revisit if | Long documents without slide-sized pages are added (for example reports with long sections), or a larger golden set shows Recall@5 below 1.0. Then try section-based chunking with a size cap, as the day1 notes suggest. |

---

# Part B — Retrieve, Answer and Measure

## B.1 Evaluation on the 13 starter questions

```text
$ python eval.py      (13 starter questions)
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.87, 'abstained_correctly': '3/3', 'answered_when_answerable': '10/10'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '3/3', 'answered_when_answerable': '10/10'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.9, 'abstained_correctly': '3/3', 'answered_when_answerable': '10/10'}
```

The first three keys come from the starter's `eval.py`, and I checked them against the verbatim starter
script. `answered_when_answerable` is an extra metric I added after Experiment 2 (see B.3) and re-ran for
every row.

## B.2 Five new questions (q14–q18) and the 18-question run

Every page below was checked by reading the page text.

| id | Question | Answer page(s) | Where the answer is |
|---|---|---|---|
| q14 | How many multiply-adds does exact brute-force search need per query over one million 768-dimensional chunks? | day2 p.3 | "about 768 million multiply-adds per query" |
| q15 | Why must permission filtering be pre-filtering rather than post-filtering? | day2 p.6, day3 p.4 | Pre/post-filtering table ("Use for: Permissions, tenancy — always"); answer key 7 |
| q16 | Which Azure service gives layout-aware parsing of tables and scanned pages? | day4 p.7, day1 p.8 | Azure table "Azure Document Intelligence (prebuilt-layout)"; parser table in the day1 notes |
| q17 | Why does BM25 give a long document a lower score for the same term frequency? | day2 p.3, day3 p.4 | "penalises long documents", "Long documents are normalised down"; answer key 4 |
| q18 | What default chunk size does Azure AI Search integrated vectorization use? | **none (unanswerable)** | day4 p.8 names integrated vectorization but never gives a default chunk size. It *sounds* answerable on purpose. |

```text
$ python eval.py      (18 questions: 14 answerable, 4 unanswerable)
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.929, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
```

**q18 is not abstained.** Its content words are `ai, azure, chunk, default, integrated, search, size,
use, vectorization`. The top chunk (day4 p.8) contains 6 of these 9, so coverage is 0.67, above the 0.5
threshold, and the assistant quotes day4 p.8 even though it never states a default size. Word-overlap
coverage cannot tell "the topic is mentioned" apart from "the fact is stated". This is a genuine
limitation, reported rather than hidden.

## B.3 Experiment 1: CHUNK_WORDS 150 → 80 (overlap stays 20)

```text
Config: CHUNK_WORDS=80 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.5 chunks=214
{'mode': 'bm25', 'recall@5': 0.929, 'mrr': 0.893, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 0.911, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
```

The number of chunks nearly doubled (113 → 214), and every mode got slightly worse. BM25 lost q03 from
the top 5 (rank 5 → 10). Vector MRR fell from 1.000 to 0.911 and hybrid from 0.929 to 0.907 (q03 moved to
rank 5, q06 to rank 2). Smaller chunks spread each slide's vocabulary over more pieces, which weakens both
the TF-IDF/LSA vectors and BM25 term statistics. In particular, the page that *quotes* the q03 question in a
code listing now wins even more clearly. **Not kept.** rag.py was restored before Experiment 2.

## B.4 Experiment 2: MIN_COVERAGE (min_coverage) 0.5 → 0.8

```text
Config: CHUNK_WORDS=150 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.8 chunks=113
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '4/4', 'answered_when_answerable': '6/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '4/4', 'answered_when_answerable': '5/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.929, 'abstained_correctly': '4/4', 'answered_when_answerable': '6/14'}
```

Recall@5 and MRR cannot change, because the threshold acts after retrieval. Abstention on unanswerable
questions improved from 3/4 to **4/4** (q18 is now refused). On the starter's three metrics this looks
like a free win. It is not. When I counted answerable questions that were *also* refused, hybrid answered
only **6 of 14** (q01, q02, q04, q06, q08, q14, q15, q16 were wrongly refused). That is why I added
`answered_when_answerable` to `eval.py`. **Not kept:** fixing one false answer cost eight false refusals.
rag.py was restored to 0.5.

## B.5 Results table

| Configuration (one change at a time, 18 questions) | Recall@5 | MRR | Abstained correctly | Answered when answerable | Kept? | Explanation |
|---|---|---|---|---|---|---|
| Baseline: BM25 only | 1.000 | 0.907 | 3/4 | 14/14 | Baseline | Finds every answer page. q03 at rank 5 and q08 at rank 2 lower MRR. |
| Vector only (LSA) | 1.000 | 1.000 | 3/4 | 14/14 | Not default | Best on this set: every answer page at rank 1. |
| Hybrid (BM25 + vector, RRF) | 1.000 | 0.929 | 3/4 | 14/14 | **Yes (default)** | Beats BM25. Kept over vector because BM25 protects exact strings such as E-4021, and the 0.071 gap is just two questions at rank 2 on a 14-question set. The slides say a gap this small is too small to call. |
| Change 1: CHUNK_WORDS 150 → 80 | 1.000 (BM25 0.929) | 0.907 (BM25 0.893) | 3/4 | 14/14 | No | Worse in every mode; BM25 lost q03 from the top 5. |
| Change 2: min_coverage 0.5 → 0.8 | 1.000 | 0.929 | 4/4 | 6/14 | No | Fixes q18 but wrongly refuses 8 of 14 answerable questions. |

Rows for changes 1 and 2 show hybrid numbers (BM25 in brackets where it differs). Full output for every
mode is in [outputs/evaluation_runs.md](outputs/evaluation_runs.md).

## B.6 Three questions checked against the PDFs

**1. Pre- vs post-filtering**
```text
$ python rag.py "What is the difference between pre-filtering and post-filtering?"
Explain parent-child retrieval and contextual retrieval Explain why rerankers are accurate but only used on a shortlist Choose between pre- and post-filtering AT A GLANCE [S1] can be precomputed. Rerank 100 candidates: 100 model calls. Rerank a million: impossible per query. Hence the funnel. Filtering Pre-filtering Post-filtering How Restrict the search [S2] document is first? 2 6 Explain why a cross-encoder is used only on a shortlist. 3 7 Why must permission filtering be pre-filtering? 3 8 [S3]
[S1] day2.pdf p.5
[S2] day2.pdf p.6
[S3] day3.pdf p.4
```
Check: day2 p.6 has the "Filtering" table that answers it (pre-filtering restricts the search to matching
chunks; post-filtering searches everything, then drops results). **[S2] is correct**, but its 25-word extract
stops at "How Restrict the search". [S1] day2 p.5 only lists the learning outcome "Choose between pre- and
post-filtering". It is the right topic, but it does not answer the question. **Verdict: partly supported.**
The right page is cited, but not first.

**2. Chunk arithmetic for 20,000 tokens**
```text
$ python rag.py "How many chunks and stored tokens for a 20,000-token document with s = 400 and o = 40?"
1 A 20,000-token document is chunked with s  400, o  40. How many chunks, and about how many tokens are stored? 1 2 [S1] the right chunk was retrieved. 4 Answer key 1. Stride 360; n = ⌈19,960 ⁄ 360⌉ = 56; stored  20,000  55  40 [S2] n = ⌈ (L − o) ⁄ (s − o) ⌉ · stored ≈ L + (n − 1)·o L  10,000 tokens Chunks Tokens [S3]
[S1] day3.pdf p.4
[S2] day3.pdf p.4
[S3] day1.pdf p.5
```
Check: day3 p.4 answer key 1 reads "Stride 360; n = ⌈19,960 / 360⌉ = 56; stored ≈ 20,000 + 55 × 40 = 22,200".
**Citation correct; the answer (56 chunks) is in [S2].** The `+`, `×` and `= 22,200` were lost in parsing
(the same defect as A.3), so the extract shows "stored 20,000 55 40". [S3] day1 p.5 has the general formula,
which also supports it.

**3. Index version in the cache key**
```text
$ python rag.py "Why must the index version be part of the cache key?"
 2.5  1.52 s, down from 2.5 s. Cache key must include the user's permission scope and the index version, or the cache leaks [S1] receive the manager's cached answer built from documents the intern cannot access. Fix: include the permission scope (and index version) in the cache key. Run [S2] permission and returns citations. • Design a cache key that cannot leak documents or serve stale answers. • Move ingestion off the request path, and [S3]
[S1] day4.pdf p.2
[S2] day4.pdf p.3
[S3] day4.pdf p.1
```
Check: day4 p.2 says "Cache key must include the user's permission scope and the index version, or the cache
leaks documents and serves stale answers". **Correct page, cited first.** The extract is cut off just before
"serves stale answers", which is the actual "why". [S3] day4 p.1 ("serve stale answers") completes it.
**Verdict: supported.**

---

# Part C — Make It Safe

## C.1 Pytest (normal run)

```text
$ python -m pytest -q
..........................................                               [100%]
42 passed in 0.11s
```

`tests/test_permission.py` holds the five required tests. They run on a small synthetic corpus (in
`tests/conftest.py`), so CI needs no PDFs. The other files add 37 more tests: chunking, retrieval, cache, and
`test_real_documents.py`, which repeats the brief's original tests on the real PDFs and skips them when the
PDFs are absent. One of them is the Part C bonus test (C.5).

## C.2 Deliberately broken permission filter

In `search()` I replaced `allowed = filter_by_permission(CHUNKS, scope)` with
`allowed = np.ones(len(CHUNKS), dtype=bool)` (at that point the suite had 41 tests):

```text
$ python -m pytest -q
FAILED tests/test_cache.py::test_staff_answer_is_never_served_to_a_student - ...
FAILED tests/test_permission.py::test_student_cannot_retrieve_staff_file - as...
FAILED tests/test_permission.py::test_student_gets_abstention_for_staff_only_answer
FAILED tests/test_real_documents.py::test_real_student_cannot_retrieve_staff_file
FAILED tests/test_real_documents.py::test_real_staff_can_read_it - assert (no...
FAILED tests/test_real_documents.py::test_real_student_never_sees_day5_in_any_mode
FAILED tests/test_retrieval.py::test_empty_scope_grants_no_access - assert [1...
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[bm25] - ...
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[vector]
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[hybrid]
10 failed, 31 passed in 0.18s
```

Both required student-isolation tests failed, as they should. (`test_real_staff_can_read_it` also failed.
With no filter, staff results are flooded by day1–4 chunks, the top chunk is no longer day5, and coverage
falls below 0.5. In the starter's ACCESS table, the `staff` role can only read day5.pdf.) The line was then
restored. `git diff` showed rag.py identical to the committed version:

```text
$ python -m pytest -q
.........................................                                [100%]
41 passed in 0.11s
```

Full failure output: [outputs/part_c_runs.md](outputs/part_c_runs.md).

## C.3 Cache key explanation

`cache_key(question, scope)` = SHA-256 of `json.dumps([normalised question, sorted(scope), INDEX_VERSION])`.

- **If the key were only the question text:** a manager and an intern ask the same question. The
  manager asks first, so the answer is built from manager-only documents and cached under that text.
  The intern then gets a cache hit and receives the manager's answer, which leaks restricted content
  without retrieval ever running for the intern. The permission filter is bypassed completely.
  `tests/test_cache.py::test_staff_answer_is_never_served_to_a_student` checks this: a staff answer is
  cached, then a student asks, and the student gets a miss and the abstention.
- **Permission scope** is in the key so that different scopes get different cache entries (sorted, so
  `["staff","student"]` equals `["student","staff"]`).
- **Index version** is in the key so that after a PDF is edited and re-indexed, old answers built from the
  previous text stop matching instead of being served as stale answers. (`build_index()` also clears the
  in-memory cache.)
- **Normalisation** (`" ".join(question.lower().split())`) makes "Same  Question" and "same question"
  share one entry, which raises the hit rate without changing the meaning.
- **SHA-256** turns an arbitrarily long input into a fixed 64-character key, and collisions are practically
  impossible. Hashing is **not encryption**: it is one-way and has no key. Anyone who guesses the question
  and scope can recompute the hash, so it protects nothing secret. It only makes a compact, deterministic key.

## C.4 Triage

```text
$ python triage.py bm25
id   in chunks rank top5 abstain [S1] ok stage      question
q03  yes          5 yes  no      no      GENERATION Why is a cross-encoder reranker only used on a shortlist?
q08  yes          2 yes  no      no      ok         How do I calculate the maximum number of chunks that fit in
(all other answerable questions: rank 1, ok)
$ python triage.py          (hybrid)
q03  yes          2 yes  no      no      ok         Why is a cross-encoder reranker only used on a shortlist?
q08  yes          2 yes  no      no      ok         How do I calculate the maximum number of chunks that fit in
```

Worst rank: **q03** (BM25 rank 5, hybrid rank 2).

| Question | In parsed chunks? | In top 5? | Stage | Fix to try |
|---|---|---|---|---|
| q03 "Why is a cross-encoder reranker only used on a shortlist?" (BM25) | yes (day2.pdf p.6, chunks c1–c3) | yes, rank 5 | **Generation** by the two-check rule. The page is in the top 5, but `answer()` quotes only the top 3, so none of the cited extracts come from day2 p.6. Root cause: ranking. | Down-weight or skip code listings when indexing (or rerank the top 50 with a cross-encoder). |

Why it ranks badly: rank 1 is **day3 p.11**, a hands-on page whose golden-set code listing contains the
question *word for word* (`{"q": "Why is a cross-encoder reranker only used on a shortlist?", ...}`), so
BM25 matches every term. Rank 3 is day3 p.4, the Saturday answer key, which *does* answer the question
("It scores each (query, chunk) pair jointly, so nothing can be precomputed…") but is not a labelled page in
the starter golden set. q08 has the same labelling gap (day3 p.4 answer key 8 and day3 p.10 also answer it).
I kept the starter labels unchanged, as instructed.

**Fix and how I would know it worked:** tag the hands-on code blocks during ingestion and exclude them from
the BM25 index (or rerank the top 50). It worked if **BM25 MRR rises above 0.907 and hybrid MRR above 0.929**,
with q03 at rank 1 in `triage.py`, while Recall@5 stays at 1.000. Not built, as the brief allows.

## C.5 Bonus: sixth test

`tests/test_real_documents.py::test_real_student_abstains_on_revisit_if_question` asks
"What should make you revisit the chunk-by-section-headings decision in the ADR template?". The answer
("Revisit if: Documents without headings are added") exists only in day5.pdf p.3. A student abstains, and
staff get `[S1] day5.pdf p.3`. It passes (part of the 42).

---

# Part D — Short Answers

**1. [N, R, R, N, R], 4 relevant chunks in total**
- Precision@5 = relevant in top 5 / 5 = 3 / 5 = **0.60**
- Recall@5 = relevant in top 5 / all relevant = 3 / 4 = **0.75**
- Reciprocal rank = 1 / rank of first relevant = 1 / 2 = **0.50**

**2. Cache hit rate for a 1.5 s average**
h × 0.1 + (1 − h) × 3 = 1.5 → 0.1h + 3 − 3h = 1.5 → 3 − 2.9h = 1.5 → 2.9h = 1.5 → h = 1.5 / 2.9 = **0.517 (about 52 %)**.

**3. Maximum chunks**
⌊(8000 − 600 − 150 − 800) / 400⌋ = ⌊6450 / 400⌋ = ⌊16.125⌋ = **16 chunks** (16 × 400 = 6,400 ≤ 6,450; 17 would need 6,800).

**4. Two things a multi-user cache key needs**
The user's **permission scope** (or tenant), so one user's answer built from documents they may see is never
served to someone who may not. And the **index version**, so answers built from an old copy of a document
stop matching after re-indexing. The question is also **normalised** (lower case, single spaces) so differences in
capitalisation or spacing hit the same entry.

**5. When standard RAG is the wrong tool**
- *Exact aggregations over structured data* ("total overtime paid last year", "Q3 sales by region"):
  top-k retrieval sees a few text chunks and would add them up wrongly. Use **SQL** (possibly text-to-SQL).
- *Live or fast-changing data* ("current stock level", "today's schedule"): an index is a snapshot. **Call the
  system's API** at question time.
  (Also: corpus-wide summaries → map-reduce or GraphRAG community summaries; a small stable knowledge base →
  put it all in the prompt.)

---

# AI Assistance Disclosure

This project was produced with **Claude Code (Anthropic's Claude Opus 5.5)** acting on a detailed
instruction file (`Claude.md`) that I wrote. The AI assistant:

- read the assignment brief and the five lecture PDFs and implemented `rag.py`, `eval.py`, `triage.py`,
  the tests, the GitHub Actions workflows and the documentation, starting from the brief's starter code;
- ran every command whose output appears here (chunk counts, the pypdf version investigation, `eval.py`,
  both experiments, the broken-filter run, `triage.py`, the manual questions) and copied the real output;
- drafted the written answers in this file, including the decision record, the experiment explanations and
  Part D.

The numbers come from these real runs on my machine and were not edited. I am responsible for reviewing this
work, re-running the commands, checking the cited pages myself, and being able to explain every part in the
demo. *(Student: edit this section to describe accurately what you personally checked or changed.)*
