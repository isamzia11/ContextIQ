# Document-Grounded RAG Assistant (Week 6 assignment)

A small, tested question-answering assistant over the five Week 6 RAG slide decks. It finds the right page,
answers with a citation, says **"The provided documents don't state this."** when it should, and hides the
staff-only file (`day5.pdf`) from students. It runs locally: no API key, no paid account, no GPU.

Author: Isam Zia · Roll no: `<ROLL_NO>` · Due 2026-12-20

## Objectives

- Parse PDFs into labelled chunks and reason about chunk arithmetic (Part A)
- Compare BM25, vector (LSA) and hybrid (RRF) retrieval with Recall@5 and MRR on a golden set (Part B)
- Enforce permissions before retrieval, use a permission-aware cache, and triage failures (Part C)

## Features

- PDF ingestion with pypdf, one-based page numbers and an ingestion summary
- 150-word chunks with 20-word overlap and `chunk_id / text / source / page / access` metadata (113 chunks)
- BM25 keyword retrieval, LSA vector retrieval (TF-IDF → TruncatedSVD(64) → Normalizer), hybrid RRF (k = 60)
- Extractive answers with `[S1] day2.pdf p.6` citations, or exact abstention
- Student/staff permission filter applied **before** ranking in every mode
- SHA-256 cache key over normalised question, sorted scope and index version, plus an in-memory cache
- Golden set of 18 questions (4 unanswerable), evaluation script, triage script
- 42 pytest tests (synthetic corpus, so CI needs no PDFs) and two GitHub Actions workflows

## Technology stack

Python 3.11 · pypdf 7.2.0 · rank-bm25 0.2.2 · scikit-learn 1.9.1 · numpy 2.4.6 · pytest 9.2.0 · GitHub Actions.
No LangChain, LlamaIndex, vector database, FAISS or external LLM.

## Architecture overview

```text
PDFs → load_documents → clean_text → create_chunks (+ metadata)
     → BM25 index + LSA index
question + scope → filter_by_permission → BM25 ranking + vector ranking → RRF
     → answer(): coverage ≥ 0.5 ? cited 25-word extracts : abstain
```

Diagrams: [docs/architecture.md](docs/architecture.md). Every function: [docs/pipeline.md](docs/pipeline.md).

## Folder structure

```text
.
├── rag.py                  # the whole RAG pipeline + CLI (based on the starter code)
├── eval.py                 # Recall@5, MRR, abstention on golden.json
├── triage.py               # failure stage per golden question
├── golden.json             # 18 questions (q01–q13 starter, q14–q18 added)
├── notes.md                # assignment answers (Parts A–D) and pasted outputs
├── tests/                  # pytest: permission (5 required), chunking, retrieval, cache, real-document
├── scripts/validate_project.py
├── docs/                   # architecture, pipeline, experiments, demo guide
├── outputs/                # raw terminal output of the recorded runs
├── .github/workflows/      # ci.yml, evaluation.yml
├── data/                   # put day1.pdf … day5.pdf here (not committed)
├── requirements.txt
└── LICENSE
```

The brief puts every file at the top level, so `rag.py`, `eval.py` and `triage.py` live there and the brief's
commands work unchanged. The tests are in `tests/`.

## Installation

```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

`pypdf` is pinned to **7.2.0** on purpose. Newer versions split letter-spaced slide headings into single
letters, and the chunk count becomes 114 instead of 113 (details in notes.md, A.1).

## PDF setup

Copy the five Week 6 slide decks into `data/`, renamed in day order:

```text
data/day1.pdf   W6 Day 1 - RAG Architecture and Document Ingestion
data/day2.pdf   W6 Day 2 - Embeddings Vector Search and Hybrid Retrieval
data/day3.pdf   W6 Day 3 - RAG Generation Citations and Evaluation
data/day4.pdf   W6 Day 4 - RAG App Integration Reliability and Azure Options
data/day5.pdf   W6 Day 5 - Project Document-Grounded Knowledge Assistant   (staff only)
```

The PDFs are listed in `.gitignore` and are never committed.

## Run the assistant

```bash
python rag.py "Why is a cross-encoder reranker only used on a shortlist?"
```
```bash
python rag.py --scope staff "How many golden questions does the capstone project require?"
```
```bash
python rag.py --mode bm25 "Which retriever finds an exact error code like E-4021?"
```

Progress messages (`[INFO] …`) go to stderr; the answer and its `[S1] file p.N` sources go to stdout.
Check the chunk count with `python -c "import rag; print(len(rag.CHUNKS))"` (prints 113).

## Run the evaluation

```bash
python eval.py
```
```bash
python triage.py
```

`triage.py bm25` and `triage.py vector` triage the other modes. Results and experiments:
[docs/experiments.md](docs/experiments.md).

## Run the tests

```bash
python -m pytest -q
```

Expected: `42 passed`. Without the PDFs, 36 pass and the 6 real-document tests are skipped.
`python scripts/validate_project.py` checks files, headers and golden.json.

## GitHub Actions

- **ci.yml** (push, pull request to `main`, manual): 1) compile and import checks, golden.json syntax;
  2) all unit tests; 3) security tests (isolation and cache keys); 4) project validation (files, headers,
  18 questions, ≥ 4 unanswerable, unique ids); 5) final status that fails if any job failed. No PDFs are
  used; real-document tests show as *skipped*.
- **evaluation.yml** (manual): validates golden.json, then runs `eval.py`, `triage.py` and pytest **only if**
  the PDFs are available through a private `RAG_PDFS_ZIP_URL` secret. Otherwise it reports "skipped" and
  produces no scores. The output is uploaded as an artifact. The authoritative evaluation is the local run.

## Security model

- `ACCESS` maps each file to roles; day5.pdf is `["staff"]`, the others `["student"]`.
- `filter_by_permission()` runs **before** ranking in BM25, vector and hybrid modes. Restricted chunks get a
  score of −inf and are removed, so they cannot appear in answers, citations or the cache. An empty scope
  allows nothing.
- `cache_key()` includes the user's scope and `INDEX_VERSION`, so one user's cached answer is never served to
  another scope, and re-indexing invalidates old answers.
- Verified by tests, including a deliberate break (`allowed = np.ones(...)`) that made 10 tests fail.

## Limitations

- Answers are 25-word extracts, not fluent prose, and can be cut off before the key phrase.
- Abstention uses word overlap, so a question that shares vocabulary with a page but asks for a fact it doesn't
  state (q18) is answered.
- LSA is fitted on 113 chunks; it is not a neural embedding model.
- Golden set: 18 questions, page-level labels, one labelled page where several pages may answer.
- The `staff` role can read only day5.pdf, as in the starter's ACCESS table.
- Text lost by pypdf (symbols, diagrams) cannot be recovered downstream.

## Submission

1. Replace `<ROLL_NO>` in every `.py` file, `notes.md` and this README with your roll number.
2. Re-run `python eval.py` and `python -m pytest -q`, and check the numbers match notes.md.
3. Build the zip **without the PDFs**:
   ```bash
   git archive --format=zip --prefix=rag-assignment/ -o rag-assignment-ROLLNO.zip HEAD
   ```
4. Upload `rag-assignment-<rollno>.zip` to the LMS (or share the repository link).
