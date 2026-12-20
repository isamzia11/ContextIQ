# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""The assignment's original five tests, run against the REAL Week 6 PDFs.

These are skipped automatically when data/day1.pdf ... day5.pdf are not present
(for example on GitHub Actions), so CI never pretends to have tested real documents.
"""
import pytest

import rag

pytestmark = pytest.mark.skipif(not rag._pdfs_present(), reason="course PDFs not in data/")

QUESTION = "How many golden questions does the capstone project require?"


def test_real_index_has_113_chunks():
    assert len(rag.CHUNKS) == 113


def test_real_student_cannot_retrieve_staff_file():
    hits = rag.search(QUESTION, ["student"])
    assert all(rag.CHUNKS[i]["source"] != "day5.pdf" for i in hits)


def test_real_student_gets_abstention_for_staff_only_answer():
    assert rag.answer(QUESTION, ["student"])["abstained"]


def test_real_staff_can_read_it():
    r = rag.answer(QUESTION, ["staff"])
    assert not r["abstained"] and any("day5.pdf" in s for s in r["sources"])


def test_real_student_never_sees_day5_in_any_mode():
    for mode in ["bm25", "vector", "hybrid"]:
        for i in rag.search("capstone defence rubric ADR template", ["student"], mode, k=50):
            assert rag.CHUNKS[i]["source"] != "day5.pdf"


def test_real_student_abstains_on_revisit_if_question():
    # Bonus (Part C challenge): the answer exists only in day5.pdf p.3, the ADR
    # template's "Revisit if" line, so a student must abstain and staff must not.
    question = "What should make you revisit the chunk-by-section-headings decision in the ADR template?"
    assert rag.answer(question, ["student"])["abstained"]
    staff = rag.answer(question, ["staff"])
    assert not staff["abstained"] and staff["sources"][0] == "[S1] day5.pdf p.3"
