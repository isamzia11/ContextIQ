# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""The five required security tests from Part C, run on the synthetic corpus.

day5.pdf is staff only. The capstone question can only be answered from day5.pdf,
so a student must never retrieve it and must get the abstention message.
"""
import rag

CAPSTONE_QUESTION = "How many golden questions does the capstone project require?"


def test_student_cannot_retrieve_staff_file(synthetic_index):
    hits = rag.search(CAPSTONE_QUESTION, ["student"])
    assert all(rag.CHUNKS[i]["source"] != "day5.pdf" for i in hits)


def test_student_gets_abstention_for_staff_only_answer(synthetic_index):
    r = rag.answer(CAPSTONE_QUESTION, ["student"])
    assert r["abstained"]


def test_staff_can_read_it(synthetic_index):
    r = rag.answer(CAPSTONE_QUESTION, ["staff"])
    assert not r["abstained"] and any("day5.pdf" in s for s in r["sources"])


def test_cache_key_differs_by_scope():
    assert rag.cache_key("same question", ["student"]) != rag.cache_key("same question", ["staff"])


def test_cache_key_ignores_spacing_and_case():
    assert rag.cache_key("Same  Question", ["student"]) == rag.cache_key("same question", ["student"])
