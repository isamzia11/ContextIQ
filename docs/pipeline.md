# Function guide: rag.py

Every function in `rag.py`, in pipeline order. Configuration constants are at the top of the file
(`CHUNK_WORDS`, `OVERLAP`, `LSA_DIMENSIONS`, `MIN_COVERAGE`, `RRF_K`, `CANDIDATES`, `ANSWER_HITS`, `WINDOW_WORDS`, `INDEX_VERSION`).

| Function | What it does | Input | Output | Why it exists | Stage |
|---|---|---|---|---|---|
| `tokenize(text)` | Lower-cases and keeps runs of `a-z 0-9 -` | string | list of tokens | One shared tokenizer, so `E-4021` stays one token | all |
| `content_words(text)` | `tokenize` minus a small stop-word list | string | list of tokens | Words that carry meaning, for BM25, coverage and extracts | retrieval, answer |
| `clean_text(text)` | Collapses runs of spaces and new lines into one space | raw page text | cleaned string | Removes layout noise without touching symbols, numbers or terms | ingestion |
| `load_documents(folder)` | Opens day1–day5 with `PdfReader`, extracts each page, prints a summary | folder path | list of `{source, page, text}` | Keeps one-based page numbers for citations; raises `FileNotFoundError` naming missing PDFs | ingestion |
| `create_chunks(pages, chunk_words, overlap)` | Slides a window of `chunk_words` words with step `chunk_words − overlap` over each page; skips chunks under 40 characters | pages | list of chunk dicts | Focused, citable pieces with `chunk_id, text, source, page, access` | chunking |
| `build_bm25_index(chunks)` | Builds `BM25Okapi` over content words | chunks | BM25 object | Keyword ranking: rare shared words score high, long chunks are normalised down | indexing |
| `build_vector_index(chunks, dimensions)` | TF-IDF → TruncatedSVD → Normalizer; lowers `dimensions` if the corpus is too small | chunks | `(vector_model, matrix)` | LSA vectors; normalised rows make a dot product equal cosine | indexing |
| `embed_query(query)` | Runs the question through the same fitted TF-IDF, SVD and normalizer | question | vector | Question and chunks must live in the same space | retrieval |
| `build_index(chunks)` | Builds both indexes, stores them in the globals, clears the cache | chunks | none | One place to (re)index; tests use it with synthetic chunks | indexing |
| `require_index()` | Raises a clear error if no index exists | none | none | Readable message instead of a crash when PDFs are missing | retrieval |
| `filter_by_permission(chunks, scope)` | `True` where `chunk.access` shares a role with `scope` | chunks, scope | boolean array | Access control **before** ranking; empty scope gives all `False` | retrieval |
| `rank_scores(scores, allowed)` | Sets restricted scores to −inf, sorts, keeps the top 50 allowed indexes | scores, mask | list of indexes | Shared ranking step for both retrievers | retrieval |
| `bm25_ranking(query, allowed)` | BM25 scores → `rank_scores` | question, mask | ranking | Keyword retriever | retrieval |
| `vector_ranking(query, allowed)` | `X @ embed_query(q)` → `rank_scores` | question, mask | ranking | Vector retriever (cosine) | retrieval |
| `reciprocal_rank_fusion(rankings, k=60)` | Sums `1/(k + rank)` per chunk over all rankings and sorts (alias `rrf`) | list of rankings | fused ranking | Hybrid retrieval using ranks, never raw scores | retrieval |
| `search(query, scope, mode, k)` | Filter → rankings → pick `bm25`, `vector` or `hybrid` → top k | question, scope, mode | chunk indexes | The single retrieval entry point used by eval, triage, tests | retrieval |
| `best_sentence(query, text, size=25)` | Tries 25-word windows (step 5) and returns the one sharing most question words | question, chunk text | 25-word extract | Short, grounded answer text taken verbatim from the chunk | answer |
| `coverage(query, chunk_text)` | Share of the question's content words found in the chunk | question, text | 0.0–1.0 | Evidence check for abstention | answer |
| `answer(query, scope, mode, k=3, min_coverage=0.5)` | Searches; abstains if top-chunk coverage < 0.5; else returns extracts with `[S1]…` and `"[S1] day2.pdf p.6"` sources | question, scope | `{answer, abstained, sources}` | Cited answer or the exact abstention sentence | answer |
| `cache_key(question, scope)` | SHA-256 of `[normalised question, sorted scope, INDEX_VERSION]` | question, scope | 64-char hex | Permission- and version-aware cache key | cache |
| `cached_answer(question, scope, mode)` | Looks up `CACHE`, otherwise calls `answer()` and stores the result | question, scope, mode | `(result, hit)` | Fast repeat answers that never cross scopes | cache |
| `main()` | `argparse` CLI: question, `--scope`, `--mode` | command line | prints answer and sources | `python rag.py "…"` | CLI |

## Other scripts

| File | Purpose |
|---|---|
| `eval.py` | `load_golden()` validates golden.json; `evaluate(mode, golden)` returns Recall@5, MRR, abstained correctly and answered when answerable. |
| `triage.py` | For each answerable question: is an answer page in the chunks (ingestion)? In the top 5 (retrieval)? Cited by the answer (generation)? Prints the stage. |
| `scripts/validate_project.py` | Required files, `.py` headers and golden.json rules (18 questions, ≥ 4 unanswerable, unique ids). Used by CI. |
