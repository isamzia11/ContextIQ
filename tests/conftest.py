# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Shared pytest fixtures.

The tests use a small SYNTHETIC corpus so they run anywhere (including GitHub
Actions) without the private course PDFs. The fixture swaps the synthetic index
into rag's globals and puts the real index back afterwards.
"""
import pytest

import rag

# Five tiny "pages", one per file name, so ACCESS applies exactly as for the real PDFs.
SYNTHETIC_PAGES = [
    {"source": "day1.pdf", "page": 1, "text": (
        "Ingestion parses each PDF into clean text. Chunking splits the text into windows "
        "with a fixed size and an overlap so that ideas cut at a boundary are not lost. "
        "Metadata such as source page and access travels with every chunk.")},
    {"source": "day2.pdf", "page": 3, "text": (
        "BM25 is a keyword ranking function that rewards rare terms and finds exact strings "
        "such as error code E-4021. Reciprocal Rank Fusion combines the BM25 ranking and the "
        "vector ranking using one over k plus rank with k equal to 60.")},
    {"source": "day3.pdf", "page": 7, "text": (
        "Recall at K measures the share of relevant chunks found in the top K results. "
        "Mean reciprocal rank averages one over the rank of the first relevant result. "
        "nDCG rewards graded relevance and position in the ranking.")},
    {"source": "day4.pdf", "page": 2, "text": (
        "The cache key must include the permission scope and the index version so the cache "
        "never leaks documents between users. Retries use exponential backoff with waits of "
        "one two four and eight seconds.")},
    {"source": "day5.pdf", "page": 2, "text": (
        "Staff only capstone brief: the capstone project requires a golden test set of at "
        "least 20 golden questions, including questions the corpus cannot answer, plus an "
        "ablation table and architecture decision records.")},
]


@pytest.fixture
def synthetic_chunks():
    return rag.create_chunks(SYNTHETIC_PAGES)


@pytest.fixture
def synthetic_index(synthetic_chunks):
    """Build the index from synthetic chunks, then restore whatever was there before."""
    saved = (rag.CHUNKS, rag.BM25, rag.VECTOR_MODEL, rag.X)
    rag.build_index(synthetic_chunks)
    yield synthetic_chunks
    rag.CHUNKS, rag.BM25, rag.VECTOR_MODEL, rag.X = saved
    rag.CACHE.clear()
