# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Tests for cleaning, ingestion errors and chunking."""
import math

import pytest

import rag


def make_page(n_words, source="day1.pdf", page=1):
    words = []
    for i in range(n_words):
        words.append(f"w{i}")
    return {"source": source, "page": page, "text": " ".join(words)}


def test_clean_text_collapses_whitespace_but_keeps_symbols():
    raw = "RRF  score(d) = \u03a3 1/(k + rank)\n\n\n  k = 60\t"
    assert rag.clean_text(raw) == "RRF score(d) = \u03a3 1/(k + rank) k = 60"
    assert rag.clean_text(None) == ""


def test_chunk_count_matches_formula():
    # n = ceil((L - o) / (s - o)) for a page longer than one chunk
    page = make_page(3000)
    chunks = rag.create_chunks([page], chunk_words=150, overlap=20)
    assert len(chunks) == math.ceil((3000 - 20) / (150 - 20)) == 23


def test_neighbouring_chunks_share_overlap_words():
    chunks = rag.create_chunks([make_page(400)], chunk_words=150, overlap=20)
    first = chunks[0]["text"].split()
    second = chunks[1]["text"].split()
    assert first[-20:] == second[:20]


def test_short_page_gives_one_chunk_and_empty_page_gives_none():
    short = make_page(30, page=2)
    empty = {"source": "day1.pdf", "page": 3, "text": ""}
    chunks = rag.create_chunks([short, empty])
    assert len(chunks) == 1
    assert chunks[0]["page"] == 2


def test_chunk_record_has_five_fields_and_correct_metadata():
    chunks = rag.create_chunks([make_page(200, source="day5.pdf", page=4)])
    first = chunks[0]
    assert set(first) == {"chunk_id", "text", "source", "page", "access"}
    assert first["chunk_id"] == "day5.pdf#p4-c1"
    assert first["source"] == "day5.pdf"
    assert first["page"] == 4
    assert first["access"] == ["staff"]


def test_chunk_ids_are_unique(synthetic_chunks):
    ids = [c["chunk_id"] for c in synthetic_chunks]
    assert len(ids) == len(set(ids))


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        rag.create_chunks([make_page(100)], chunk_words=20, overlap=20)


def test_missing_pdfs_raise_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        rag.load_documents(str(tmp_path))
    assert "day1.pdf" in str(error.value)
    assert "day5.pdf" in str(error.value)
