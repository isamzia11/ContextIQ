# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Mini RAG: parse -> chunk -> index (BM25 + LSA vectors) -> search -> cited answer or abstain.

This file is a faithful, more readable version of the assignment's starter rag.py.
The behaviour (tokeniser, chunking, BM25, LSA, RRF, answer selection and abstention
rule) is the same as the starter code, so the numbers match what the starter prints.
The extra pieces asked for by the assignment are: an ingestion summary, a
permission-aware cache (Part C) and a small command-line interface.

Run:
    python rag.py "Why is a cross-encoder reranker only used on a shortlist?"
    python rag.py --scope staff --mode bm25 "How many golden questions does the capstone project require?"
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

# ---------------------------------------------------------------------------
# Configuration (all tunable values live here)
# ---------------------------------------------------------------------------

DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Who may read which file. day5.pdf is "staff only" on purpose (permission test).
ACCESS = {
    "day1.pdf": ["student"],
    "day2.pdf": ["student"],
    "day3.pdf": ["student"],
    "day4.pdf": ["student"],
    "day5.pdf": ["staff"],
}

CHUNK_WORDS = 150        # words per chunk
OVERLAP = 20             # words shared by two neighbouring chunks
MIN_CHUNK_CHARS = 40     # chunks shorter than this are skipped (near-empty pages)
LSA_DIMENSIONS = 64      # number of TruncatedSVD components
RRF_K = 60               # constant k in Reciprocal Rank Fusion
CANDIDATES = 50          # how many results each retriever passes on to fusion
MIN_COVERAGE = 0.5       # abstain if the top chunk covers < 50% of the question's words
ANSWER_HITS = 3          # number of chunks quoted in an answer
WINDOW_WORDS = 25        # length of the extract taken from each chunk

ABSTAIN = "The provided documents don't state this."

# Small stop-word list used by BM25, answer selection and the coverage check.
STOP = set(
    "a an and are as at be by do does for from how in is it of on or the to what "
    "when which who why with you your i my can should".split()
)

# Change this whenever the documents are re-indexed, so old cache entries stop matching.
INDEX_VERSION = "2026-12-20"


def log(message: str) -> None:
    """Print progress messages to stderr so stdout only contains answers."""
    print(message, file=sys.stderr)


# ---------------------------------------------------------------------------
# Tokenising
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lower-case the text and keep runs of letters, digits and hyphens."""
    return re.findall(r"[a-z0-9\-]+", text.lower())


def content_words(text: str) -> list[str]:
    """Tokens of the text with stop words removed."""
    words = []
    for word in tokenize(text):
        if word not in STOP:
            words.append(word)
    return words


# ---------------------------------------------------------------------------
# Step 1 and 2: ingestion and cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Collapse every run of spaces, tabs and line breaks into one space.

    Nothing else is removed, so punctuation, numbers, symbols and technical
    terms stay exactly as the PDF parser produced them.
    """
    if text is None:
        return ""
    return " ".join(text.split())


def load_documents(folder: str = DATA_FOLDER) -> list[dict]:
    """Read day1.pdf ... day5.pdf page by page.

    Returns one record per page: {"source", "page", "text"}. Page numbers are
    one-based, the same numbers a PDF viewer shows, and they are used in citations.
    Raises FileNotFoundError naming every missing PDF (never ignores them silently).
    """
    missing = []
    for name in ACCESS:
        if not os.path.exists(os.path.join(folder, name)):
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            f"Missing PDF(s) in '{folder}': {', '.join(missing)}. "
            "Copy the five Week 6 slide decks into data/ as day1.pdf ... day5.pdf."
        )

    pages = []
    empty_pages = 0
    for name in ACCESS:  # day1.pdf .. day5.pdf, in day order
        reader = PdfReader(os.path.join(folder, name))
        for page_number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text())
            if text == "":
                empty_pages += 1
            pages.append({"source": name, "page": page_number, "text": text})
        log(f"[INFO] Loaded {name} ({len(reader.pages)} pages)")

    log(f"[INFO] Documents loaded: {len(ACCESS)}")
    log(f"[INFO] Total pages processed: {len(pages)}")
    log(f"[INFO] Pages containing text: {len(pages) - empty_pages}")
    log(f"[INFO] Empty pages: {empty_pages}")
    return pages


# ---------------------------------------------------------------------------
# Step 3: chunking
# ---------------------------------------------------------------------------

def create_chunks(pages: list[dict], chunk_words: int = None, overlap: int = None) -> list[dict]:
    """Split every page into overlapping word windows.

    Each window starts (chunk_words - overlap) words after the previous one, so
    neighbouring chunks share `overlap` words. Chunks never cross a page
    boundary, which keeps the page number in every citation exact.
    """
    if chunk_words is None:
        chunk_words = CHUNK_WORDS
    if overlap is None:
        overlap = OVERLAP
    if overlap >= chunk_words:
        raise ValueError("OVERLAP must be smaller than CHUNK_WORDS")

    step = chunk_words - overlap
    chunks = []
    for page in pages:
        words = page["text"].split()
        # At least one window per page, even for short or empty pages.
        last_start = max(len(words) - overlap, 1)
        window_number = 0
        for start in range(0, last_start, step):
            window_number += 1
            text = " ".join(words[start:start + chunk_words])
            if len(text) < MIN_CHUNK_CHARS:
                continue  # skip near-empty pages
            chunk = {
                "chunk_id": f"{page['source']}#p{page['page']}-c{window_number}",
                "text": text,
                "source": page["source"],
                "page": page["page"],
                # Unknown files default to student, exactly like the starter code.
                "access": ACCESS.get(page["source"], ["student"]),
            }
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Step 4 and 5: indexes
# ---------------------------------------------------------------------------

def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Keyword index: BM25 scores chunks by shared, rare words."""
    tokenized = []
    for chunk in chunks:
        tokenized.append(content_words(chunk["text"]))
    return BM25Okapi(tokenized)


def build_vector_index(chunks: list[dict], dimensions: int = None):
    """LSA index: TF-IDF -> TruncatedSVD -> Normalizer.

    Returns (vector_model, matrix). `vector_model` is a dict holding the three
    fitted steps so a question can be projected into the same space.
    Rows of `matrix` have length 1, so a dot product equals cosine similarity.
    This is Latent Semantic Analysis, not a neural (transformer) embedding.
    """
    if dimensions is None:
        dimensions = LSA_DIMENSIONS

    texts = []
    for chunk in chunks:
        texts.append(chunk["text"])

    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    tfidf_matrix = tfidf.fit_transform(texts)

    # SVD cannot have more components than (samples - 1) or (features - 1).
    # On the real slides 64 is fine; tiny test corpora need fewer.
    limit = min(tfidf_matrix.shape[0], tfidf_matrix.shape[1]) - 1
    if dimensions > limit:
        log(f"[INFO] LSA dimensions reduced from {dimensions} to {max(limit, 1)} (small corpus)")
        dimensions = max(limit, 1)

    svd = TruncatedSVD(dimensions, random_state=0)
    normalizer = Normalizer()
    matrix = normalizer.fit_transform(svd.fit_transform(tfidf_matrix))

    vector_model = {"tfidf": tfidf, "svd": svd, "normalizer": normalizer}
    return vector_model, matrix


def embed_query(query: str) -> np.ndarray:
    """Project a question into the same LSA space as the chunks."""
    step1 = VECTOR_MODEL["tfidf"].transform([query])
    step2 = VECTOR_MODEL["svd"].transform(step1)
    step3 = VECTOR_MODEL["normalizer"].transform(step2)
    return step3[0]


# Global index state (filled by build_index)
CHUNKS: list[dict] = []
BM25 = None
VECTOR_MODEL = None
X = None


def build_index(chunks: list[dict]) -> None:
    """Build both indexes for a list of chunks and store them in the globals."""
    global CHUNKS, BM25, VECTOR_MODEL, X
    if not chunks:
        raise ValueError("Cannot build an index from zero chunks")
    log(f"[INFO] Total chunks: {len(chunks)}")
    log("[INFO] Building BM25 index...")
    bm25 = build_bm25_index(chunks)
    log("[INFO] Building LSA index...")
    vector_model, matrix = build_vector_index(chunks)
    CHUNKS = chunks
    BM25 = bm25
    VECTOR_MODEL = vector_model
    X = matrix
    CACHE.clear()  # answers from an older index must never be served
    log("[INFO] RAG system ready.")


def require_index() -> None:
    if not CHUNKS:
        raise RuntimeError(
            "The index is empty because the PDFs were not loaded. "
            "Put day1.pdf ... day5.pdf in data/ and try again."
        )


# ---------------------------------------------------------------------------
# Step 6 and 7: permission filter, rankings, hybrid fusion
# ---------------------------------------------------------------------------

def filter_by_permission(chunks: list[dict], scope: list[str]) -> np.ndarray:
    """True for every chunk the user may read.

    A chunk is allowed only if its access list shares a role with the user's
    scope. An empty scope therefore allows nothing. This mask is applied BEFORE
    ranking, so restricted chunks never reach the answer step.
    """
    user_roles = set(scope)
    allowed = []
    for chunk in chunks:
        allowed.append(bool(set(chunk["access"]) & user_roles))
    return np.array(allowed, dtype=bool)


def rank_scores(scores: np.ndarray, allowed: np.ndarray) -> list[int]:
    """Chunk indexes sorted from best to worst score, restricted chunks removed."""
    scores = scores.copy()
    scores[~allowed] = -np.inf  # restricted chunks can never rank
    order = np.argsort(-scores)[:CANDIDATES]
    ranking = []
    for i in order:
        if allowed[i]:
            ranking.append(int(i))
    return ranking


def bm25_ranking(query: str, allowed: np.ndarray) -> list[int]:
    scores = BM25.get_scores(content_words(query))
    return rank_scores(scores, allowed)


def vector_ranking(query: str, allowed: np.ndarray) -> list[int]:
    scores = X @ embed_query(query)  # cosine similarity, vectors are normalised
    return rank_scores(scores, allowed)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = None) -> list[int]:
    """Combine rankings with RRF(d) = sum over rankings of 1 / (k + rank(d)).

    Only ranks are used, never raw scores, because BM25 scores and cosine
    similarities are on different scales.
    """
    if k is None:
        k = RRF_K
    scores = {}
    for ranking in rankings:
        for rank, chunk_index in enumerate(ranking, start=1):
            scores[chunk_index] = scores.get(chunk_index, 0) + 1 / (k + rank)
    # Highest fused score first (Python's sort keeps ties in insertion order).
    return sorted(scores, key=lambda chunk_index: -scores[chunk_index])


# Short alias with the starter code's name.
rrf = reciprocal_rank_fusion


def search(query: str, scope: list[str], mode: str = "hybrid", k: int = 5) -> list[int]:
    """Return the indexes of the top-k chunks. The permission filter is applied BEFORE ranking."""
    require_index()
    if mode not in ("bm25", "vector", "hybrid"):
        raise ValueError(f"Unknown mode '{mode}'. Use bm25, vector or hybrid.")

    allowed = filter_by_permission(CHUNKS, scope)
    keyword_rank = bm25_ranking(query, allowed)
    vector_rank = vector_ranking(query, allowed)

    if mode == "bm25":
        ranked = keyword_rank
    elif mode == "vector":
        ranked = vector_rank
    else:
        ranked = reciprocal_rank_fusion([keyword_rank, vector_rank])
    return ranked[:k]


# ---------------------------------------------------------------------------
# Step 8: extractive answer with citations, or abstain
# ---------------------------------------------------------------------------

def best_sentence(query: str, text: str, size: int = None) -> str:
    """The `size`-word window of the chunk that shares the most words with the question."""
    if size is None:
        size = WINDOW_WORDS
    question_words = set(content_words(query))
    words = text.split()

    best_start = 0
    best_overlap = -1
    for start in range(0, max(len(words) - size, 0) + 1, 5):
        window = " ".join(words[start:start + size])
        overlap = len(question_words & set(content_words(window)))
        if overlap > best_overlap:  # strict ">" keeps the first best window
            best_overlap = overlap
            best_start = start
    return " ".join(words[best_start:best_start + size])


def coverage(query: str, chunk_text: str) -> float:
    """Share of the question's content words that appear in the chunk (0.0 to 1.0)."""
    question_words = set(content_words(query))
    if not question_words:
        return 0.0
    found = question_words & set(content_words(chunk_text))
    return len(found) / len(question_words)


def answer(query: str, scope: list[str], mode: str = "hybrid", k: int = None,
           min_coverage: float = None) -> dict:
    """Retrieve, then either quote the best windows with citations or abstain."""
    if k is None:
        k = ANSWER_HITS
    if min_coverage is None:
        min_coverage = MIN_COVERAGE

    hits = search(query, scope, mode, k)
    if hits:
        top_coverage = coverage(query, CHUNKS[hits[0]]["text"])
    else:
        top_coverage = 0.0

    if top_coverage < min_coverage:  # not enough evidence: abstain without answering
        return {"answer": ABSTAIN, "abstained": True, "sources": []}

    lines = []
    sources = []
    for n, chunk_index in enumerate(hits, start=1):
        chunk = CHUNKS[chunk_index]
        lines.append(f"{best_sentence(query, chunk['text'])} [S{n}]")
        sources.append(f"[S{n}] {chunk['source']} p.{chunk['page']}")
    return {"answer": " ".join(lines), "abstained": False, "sources": sources}


# ---------------------------------------------------------------------------
# Part C: permission-aware cache
# ---------------------------------------------------------------------------

def cache_key(question: str, scope: list[str]) -> str:
    """SHA-256 of (normalised question, sorted scope, index version)."""
    norm = " ".join(question.lower().split())
    payload = json.dumps([norm, sorted(scope), INDEX_VERSION])
    return hashlib.sha256(payload.encode()).hexdigest()


CACHE: dict[str, dict] = {}


def cached_answer(question: str, scope: list[str], mode: str = "hybrid") -> tuple[dict, bool]:
    """answer() with an in-memory cache. Returns (result, was_cache_hit)."""
    key = cache_key(question, scope) + ":" + mode
    if key in CACHE:
        return CACHE[key], True
    result = answer(question, scope, mode)
    CACHE[key] = result
    return result, False


# ---------------------------------------------------------------------------
# Build the index when the module is imported (same as the starter code)
# ---------------------------------------------------------------------------

def _pdfs_present(folder: str = DATA_FOLDER) -> bool:
    for name in ACCESS:
        if not os.path.exists(os.path.join(folder, name)):
            return False
    return True


log("[INFO] Loading documents...")
if _pdfs_present():
    log("[INFO] Creating chunks...")
    build_index(create_chunks(load_documents()))
else:
    # Unit tests (and CI) run without the course PDFs and build their own index.
    # Anything that needs the real index raises a clear error via require_index().
    log("[WARN] PDFs not found in data/; the real-document index was NOT built.")


# ---------------------------------------------------------------------------
# Step 9: command-line interface
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Week 6 slides a question.")
    parser.add_argument("question", nargs="*", help="the question (wrap it in quotes)")
    parser.add_argument("--scope", default="student", choices=["student", "staff"],
                        help="who is asking (default: student)")
    parser.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid"],
                        help="retrieval method (default: hybrid)")
    args = parser.parse_args()

    question = " ".join(args.question) or "What is the formula for Reciprocal Rank Fusion?"
    try:
        result, _ = cached_answer(question, [args.scope], args.mode)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    log(f"[QUERY] {question}")
    log(f"[RETRIEVAL] {args.mode} (scope: {args.scope})")
    print(result["answer"])
    for source in result["sources"]:
        print(source)


if __name__ == "__main__":
    main()
