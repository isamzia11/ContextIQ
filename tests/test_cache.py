# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Tests for the permission-aware cache."""
import rag

QUESTION = "How many golden questions does the capstone project require?"


def test_cache_key_is_a_sha256_hex_digest():
    key = rag.cache_key("What is BM25?", ["student"])
    assert len(key) == 64
    int(key, 16)  # raises ValueError if it is not hexadecimal


def test_cache_key_is_deterministic_and_ignores_scope_order():
    assert rag.cache_key("q", ["staff", "student"]) == rag.cache_key("q", ["student", "staff"])
    assert rag.cache_key("q", ["student"]) == rag.cache_key("q", ["student"])


def test_cache_key_changes_with_index_version(monkeypatch):
    before = rag.cache_key("same question", ["student"])
    monkeypatch.setattr(rag, "INDEX_VERSION", "2027-01-01")
    assert rag.cache_key("same question", ["student"]) != before


def test_cache_key_differs_for_different_questions():
    assert rag.cache_key("question one", ["student"]) != rag.cache_key("question two", ["student"])


def test_second_identical_question_is_a_cache_hit(synthetic_index):
    first, hit1 = rag.cached_answer("What must the cache key include?", ["student"])
    second, hit2 = rag.cached_answer("  what must the CACHE key include?", ["student"])
    assert (hit1, hit2) == (False, True)
    assert first == second


def test_staff_answer_is_never_served_to_a_student(synthetic_index):
    staff, _ = rag.cached_answer(QUESTION, ["staff"])
    student, student_hit = rag.cached_answer(QUESTION, ["student"])
    assert not staff["abstained"]
    assert student_hit is False
    assert student["abstained"]


def test_rebuilding_the_index_clears_the_cache(synthetic_index):
    rag.cached_answer("What must the cache key include?", ["student"])
    assert rag.CACHE
    rag.build_index(synthetic_index)
    assert rag.CACHE == {}
