# Architecture

A small, local, command-line RAG system. No external LLM, no API key, no GPU, no database.
Everything is in memory and rebuilt in about a second when `rag.py` is imported.

## End-to-end pipeline

```mermaid
flowchart TD
    A["data/day1.pdf … day5.pdf"] --> B["Ingestion<br/>load_documents(): pypdf, page by page"]
    B --> C["Text cleaning<br/>clean_text(): collapse whitespace only"]
    C --> D["Chunking<br/>create_chunks(): 150 words, 20 overlap, per page"]
    D --> E["Metadata<br/>chunk_id · source · page · access"]
    E --> F1["BM25 index<br/>build_bm25_index()"]
    E --> F2["LSA index<br/>TF-IDF → TruncatedSVD(64) → Normalizer"]
    Q["Question + user scope"] --> P["Permission filter<br/>filter_by_permission() — BEFORE ranking"]
    F1 --> R1["BM25 ranking (top 50 allowed)"]
    F2 --> R2["Vector ranking (top 50 allowed)"]
    P --> R1
    P --> R2
    R1 --> H["Hybrid: Reciprocal Rank Fusion<br/>Σ 1/(60 + rank)"]
    R2 --> H
    H --> S["Answer selection<br/>coverage of question words in top chunk"]
    S -->|"coverage ≥ 0.5"| OK["Extract 25-word windows<br/>+ citations [S1] day2.pdf p.6"]
    S -->|"coverage < 0.5"| NO["Abstain:<br/>The provided documents don't state this."]
```

Two workflows, as in day1.pdf p.5:
- **Indexing (offline):** ingestion → cleaning → chunking → metadata → both indexes. Runs at import time.
- **Retrieval (per question):** permission filter → BM25 and vector rankings → RRF → answer or abstain.

`search(..., mode=)` can return the BM25 ranking, the vector ranking, or the fused hybrid ranking.

## Access control

```mermaid
flowchart LR
    U1["Student<br/>scope = ['student']"] --> F{"chunk.access ∩ scope<br/>non-empty?"}
    U2["Staff<br/>scope = ['staff']"] --> F
    F -->|"day1–day4 chunks, student"| A1["allowed"]
    F -->|"day5 chunks, student"| X["removed before ranking<br/>(score = −inf)"]
    F -->|"day5 chunks, staff"| A2["allowed"]
    A1 --> RANK["BM25 / vector / hybrid ranking"]
    A2 --> RANK
    RANK --> CACHE["Cache key = SHA-256(norm question, sorted scope, INDEX_VERSION)"]
```

- The filter runs **before** ranking in every mode. A restricted chunk never gets a rank, so it can never
  reach the answer, the citations, or the cache. Hiding citations afterwards would already be a leak
  (day4.pdf p.3).
- An empty scope matches nothing.
- With the starter's ACCESS table, `staff` may read only day5.pdf (day1–4 are tagged `student`). That is the
  assignment's design. A real system would give staff `["student", "staff"]`.

## Design choices

| Choice | Why |
|---|---|
| Word windows within a page | Exact page citations; reproduces the brief's 113 chunks. |
| BM25 + LSA, fused with RRF | Keyword search catches exact strings (E-4021); LSA catches related wording. RRF uses ranks because the two score scales are not comparable. |
| LSA, not neural embeddings | No download or GPU. It is TF-IDF + SVD fitted on this corpus (classical Latent Semantic Analysis). |
| Extractive answers | The brief's starter selects text; no LLM means nothing can be invented, and every word shown is in the cited chunk. |
| In-memory dict cache | Educational; the key design (scope + version) is what matters. |
| pypdf pinned to 7.2.0 | pypdf 7.3+ splits letter-spaced headings into single letters and changes the chunk count (notes.md A.1). |
