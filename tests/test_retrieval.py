# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Tests for BM25, LSA, RRF, permission filtering and answer selection."""
import re

import pytest

import rag


def test_rrf_matches_the_slide_example():
    # day3.pdf p.4, problem 5: BM25 A,B,C and vector C,A,D -> A first, C second
    assert rag.reciprocal_rank_fusion([["A", "B", "C"], ["C", "A", "D"]]) == ["A", "C", "B", "D"]


def test_rrf_uses_ranks_not_scores():
    # D1 is 2nd and 1st -> 1/62 + 1/61 beats D3 (1st and 3rd) -> 1/61 + 1/63
    fused = rag.reciprocal_rank_fusion([["D3", "D1", "D7"], ["D1", "D5", "D3"]])
    assert fused == ["D1", "D3", "D5", "D7"]


def test_empty_scope_grants_no_access(synthetic_index):
    allowed = rag.filter_by_permission(rag.CHUNKS, [])
    assert not allowed.any()
    assert rag.search("BM25 keyword ranking", []) == []


def test_filter_marks_only_day5_as_staff(synthetic_index):
    student = rag.filter_by_permission(rag.CHUNKS, ["student"])
    for chunk, ok in zip(rag.CHUNKS, student):
        assert ok == (chunk["source"] != "day5.pdf")


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_every_mode_respects_permissions(synthetic_index, mode):
    hits = rag.search("capstone golden questions ablation table", ["student"], mode, k=10)
    assert hits, "students should still get their own chunks"
    for i in hits:
        assert rag.CHUNKS[i]["source"] != "day5.pdf"


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_staff_can_retrieve_staff_chunk_in_every_mode(synthetic_index, mode):
    hits = rag.search("capstone golden questions ablation table", ["staff"], mode, k=1)
    assert rag.CHUNKS[hits[0]]["source"] == "day5.pdf"


def test_bm25_finds_exact_error_code(synthetic_index):
    hits = rag.search("error code E-4021", ["student"], "bm25", k=1)
    assert rag.CHUNKS[hits[0]]["source"] == "day2.pdf"


def test_lsa_dimensions_are_reduced_for_a_tiny_corpus(synthetic_index):
    # 5 synthetic chunks cannot support 64 SVD components
    assert rag.VECTOR_MODEL["svd"].n_components < rag.LSA_DIMENSIONS
    assert rag.X.shape[0] == len(rag.CHUNKS)


def test_unknown_mode_is_rejected(synthetic_index):
    with pytest.raises(ValueError):
        rag.search("anything", ["student"], mode="neural")


def test_answer_cites_source_and_page(synthetic_index):
    r = rag.answer("What must the cache key include?", ["student"])
    assert not r["abstained"]
    assert r["answer"].rstrip().endswith("]")
    assert re.fullmatch(r"\[S1\] day4\.pdf p\.2", r["sources"][0])


def test_off_topic_question_abstains_with_exact_message(synthetic_index):
    r = rag.answer("What is the parking fee at the Lahore office?", ["student"])
    assert r == {"answer": "The provided documents don't state this.", "abstained": True, "sources": []}


def test_search_without_an_index_gives_a_clear_error(synthetic_index):
    rag.CHUNKS = []
    with pytest.raises(RuntimeError):
        rag.search("anything", ["student"])
