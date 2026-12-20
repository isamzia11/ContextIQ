# Part C raw outputs

## 1. Normal run
```text
$ python -m pytest -q
.........................................                                [100%]
41 passed in 0.11s
```

## 2. Deliberately broken permission filter

In `search()` the line `allowed = filter_by_permission(CHUNKS, scope)` was replaced with `allowed = np.ones(len(CHUNKS), dtype=bool)`.

```text
$ python -m pytest -q
FAILED tests/test_cache.py::test_staff_answer_is_never_served_to_a_student - ...
FAILED tests/test_permission.py::test_student_cannot_retrieve_staff_file - as...
FAILED tests/test_permission.py::test_student_gets_abstention_for_staff_only_answer
FAILED tests/test_real_documents.py::test_real_student_cannot_retrieve_staff_file
FAILED tests/test_real_documents.py::test_real_staff_can_read_it - assert (no...
FAILED tests/test_real_documents.py::test_real_student_never_sees_day5_in_any_mode
FAILED tests/test_retrieval.py::test_empty_scope_grants_no_access - assert [1...
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[bm25] - ...
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[vector]
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[hybrid]
10 failed, 31 passed in 0.18s
```

<details><summary>Full failure output</summary>

```text
.....F.........FF....F.FF..F.FFF.........                                [100%]
=================================== FAILURES ===================================
________________ test_staff_answer_is_never_served_to_a_student ________________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]

    def test_staff_answer_is_never_served_to_a_student(synthetic_index):
        staff, _ = rag.cached_answer(QUESTION, ["staff"])
        student, student_hit = rag.cached_answer(QUESTION, ["student"])
        assert not staff["abstained"]
        assert student_hit is False
>       assert student["abstained"]
E       assert False

tests/test_cache.py:41: AssertionError
---------------------------- Captured stderr setup -----------------------------
___________________ test_student_cannot_retrieve_staff_file ____________________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]

    def test_student_cannot_retrieve_staff_file(synthetic_index):
        hits = rag.search(CAPSTONE_QUESTION, ["student"])
>       assert all(rag.CHUNKS[i]["source"] != "day5.pdf" for i in hits)
E       assert False
E        +  where False = all(<generator object test_student_cannot_retrieve_staff_file.<locals>.<genexpr> at 0x10bc476b0>)

tests/test_permission.py:14: AssertionError
---------------------------- Captured stderr setup -----------------------------
______________ test_student_gets_abstention_for_staff_only_answer ______________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]

    def test_student_gets_abstention_for_staff_only_answer(synthetic_index):
        r = rag.answer(CAPSTONE_QUESTION, ["student"])
>       assert r["abstained"]
E       assert False

tests/test_permission.py:19: AssertionError
---------------------------- Captured stderr setup -----------------------------
_________________ test_real_student_cannot_retrieve_staff_file _________________

    def test_real_student_cannot_retrieve_staff_file():
        hits = rag.search(QUESTION, ["student"])
>       assert all(rag.CHUNKS[i]["source"] != "day5.pdf" for i in hits)
E       assert False
E        +  where False = all(<generator object test_real_student_cannot_retrieve_staff_file.<locals>.<genexpr> at 0x1078af030>)

tests/test_real_documents.py:22: AssertionError
_________________________ test_real_staff_can_read_it __________________________

    def test_real_staff_can_read_it():
        r = rag.answer(QUESTION, ["staff"])
>       assert not r["abstained"] and any("day5.pdf" in s for s in r["sources"])
E       assert (not True)

tests/test_real_documents.py:31: AssertionError
________________ test_real_student_never_sees_day5_in_any_mode _________________

    def test_real_student_never_sees_day5_in_any_mode():
        for mode in ["bm25", "vector", "hybrid"]:
            for i in rag.search("capstone defence rubric ADR template", ["student"], mode, k=50):
>               assert rag.CHUNKS[i]["source"] != "day5.pdf"
E               AssertionError: assert 'day5.pdf' != 'day5.pdf'

tests/test_real_documents.py:37: AssertionError
______________________ test_empty_scope_grants_no_access _______________________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]

    def test_empty_scope_grants_no_access(synthetic_index):
        allowed = rag.filter_by_permission(rag.CHUNKS, [])
        assert not allowed.any()
>       assert rag.search("BM25 keyword ranking", []) == []
E       assert [1, 2, 0, 4, 3] == []
E         
E         Left contains 5 more items, first extra item: 1
E         Use -v to get more diff

tests/test_retrieval.py:24: AssertionError
---------------------------- Captured stderr setup -----------------------------
__________________ test_every_mode_respects_permissions[bm25] __________________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]
mode = 'bm25'

    @pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
    def test_every_mode_respects_permissions(synthetic_index, mode):
        hits = rag.search("capstone golden questions ablation table", ["student"], mode, k=10)
        assert hits, "students should still get their own chunks"
        for i in hits:
>           assert rag.CHUNKS[i]["source"] != "day5.pdf"
E           AssertionError: assert 'day5.pdf' != 'day5.pdf'

tests/test_retrieval.py:38: AssertionError
---------------------------- Captured stderr setup -----------------------------
_________________ test_every_mode_respects_permissions[vector] _________________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]
mode = 'vector'

    @pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
    def test_every_mode_respects_permissions(synthetic_index, mode):
        hits = rag.search("capstone golden questions ablation table", ["student"], mode, k=10)
        assert hits, "students should still get their own chunks"
        for i in hits:
>           assert rag.CHUNKS[i]["source"] != "day5.pdf"
E           AssertionError: assert 'day5.pdf' != 'day5.pdf'

tests/test_retrieval.py:38: AssertionError
---------------------------- Captured stderr setup -----------------------------
_________________ test_every_mode_respects_permissions[hybrid] _________________

synthetic_index = [{'chunk_id': 'day1.pdf#p1-c1', 'text': 'Ingestion parses each PDF into clean text. Chunking splits the text into wind...orpus cannot answer, plus an ablation table and architecture decision records.', 'source': 'day5.pdf', 'page': 2, ...}]
mode = 'hybrid'

    @pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
    def test_every_mode_respects_permissions(synthetic_index, mode):
        hits = rag.search("capstone golden questions ablation table", ["student"], mode, k=10)
        assert hits, "students should still get their own chunks"
        for i in hits:
>           assert rag.CHUNKS[i]["source"] != "day5.pdf"
E           AssertionError: assert 'day5.pdf' != 'day5.pdf'

tests/test_retrieval.py:38: AssertionError
---------------------------- Captured stderr setup -----------------------------
=========================== short test summary info ============================
FAILED tests/test_cache.py::test_staff_answer_is_never_served_to_a_student - ...
FAILED tests/test_permission.py::test_student_cannot_retrieve_staff_file - as...
FAILED tests/test_permission.py::test_student_gets_abstention_for_staff_only_answer
FAILED tests/test_real_documents.py::test_real_student_cannot_retrieve_staff_file
FAILED tests/test_real_documents.py::test_real_staff_can_read_it - assert (no...
FAILED tests/test_real_documents.py::test_real_student_never_sees_day5_in_any_mode
FAILED tests/test_retrieval.py::test_empty_scope_grants_no_access - assert [1...
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[bm25] - ...
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[vector]
FAILED tests/test_retrieval.py::test_every_mode_respects_permissions[hybrid]
10 failed, 31 passed in 0.18s
```

</details>

## 3. Filter restored (rag.py identical to the committed version)
```text
$ python -m pytest -q
.........................................                                [100%]
41 passed in 0.11s
```

## 4. Triage (python triage.py [mode])
```text
Triage mode: hybrid
id   in chunks rank top5 abstain [S1] ok stage      question
q01  yes          1 yes  no      yes     ok         How many input tokens does the send-everything approach need
q02  yes          1 yes  no      yes     ok         Which value of k is commonly used in Reciprocal Rank Fusion?
q03  yes          2 yes  no      no      ok         Why is a cross-encoder reranker only used on a shortlist?
q04  yes          1 yes  no      yes     ok         What must the cache key include in a multi-user RAG system?
q05  yes          1 yes  no      yes     ok         What are the exponential backoff waits for retries?
q06  yes          1 yes  no      yes     ok         What is the difference between faithfulness and answer relev
q07  yes          1 yes  no      yes     ok         Which metric rewards graded relevance and position in the ra
q08  yes          2 yes  no      no      ok         How do I calculate the maximum number of chunks that fit in 
q09  yes          1 yes  no      yes     ok         Which retriever finds an exact error code like E-4021?
q10  yes          1 yes  no      yes     ok         A PDF was edited this morning and users still get the old an
q14  yes          1 yes  no      yes     ok         How many multiply-adds does exact brute-force search need pe
q15  yes          1 yes  no      yes     ok         Why must permission filtering be pre-filtering rather than p
q16  yes          1 yes  no      yes     ok         Which Azure service gives layout-aware parsing of tables and
q17  yes          1 yes  no      yes     ok         Why does BM25 give a long document a lower score for the sam

Triage mode: bm25
id   in chunks rank top5 abstain [S1] ok stage      question
q01  yes          1 yes  no      yes     ok         How many input tokens does the send-everything approach need
q02  yes          1 yes  no      yes     ok         Which value of k is commonly used in Reciprocal Rank Fusion?
q03  yes          5 yes  no      no      GENERATION Why is a cross-encoder reranker only used on a shortlist?
q04  yes          1 yes  no      yes     ok         What must the cache key include in a multi-user RAG system?
q05  yes          1 yes  no      yes     ok         What are the exponential backoff waits for retries?
q06  yes          1 yes  no      yes     ok         What is the difference between faithfulness and answer relev
q07  yes          1 yes  no      yes     ok         Which metric rewards graded relevance and position in the ra
q08  yes          2 yes  no      no      ok         How do I calculate the maximum number of chunks that fit in 
q09  yes          1 yes  no      yes     ok         Which retriever finds an exact error code like E-4021?
q10  yes          1 yes  no      yes     ok         A PDF was edited this morning and users still get the old an
q14  yes          1 yes  no      yes     ok         How many multiply-adds does exact brute-force search need pe
q15  yes          1 yes  no      yes     ok         Why must permission filtering be pre-filtering rather than p
q16  yes          1 yes  no      yes     ok         Which Azure service gives layout-aware parsing of tables and
q17  yes          1 yes  no      yes     ok         Why does BM25 give a long document a lower score for the sam

Triage mode: vector
id   in chunks rank top5 abstain [S1] ok stage      question
q01  yes          1 yes  no      yes     ok         How many input tokens does the send-everything approach need
q02  yes          1 yes  no      yes     ok         Which value of k is commonly used in Reciprocal Rank Fusion?
q03  yes          1 yes  no      yes     ok         Why is a cross-encoder reranker only used on a shortlist?
q04  yes          1 yes  no      yes     ok         What must the cache key include in a multi-user RAG system?
q05  yes          1 yes  no      yes     ok         What are the exponential backoff waits for retries?
q06  yes          1 yes  no      yes     ok         What is the difference between faithfulness and answer relev
q07  yes          1 yes  no      yes     ok         Which metric rewards graded relevance and position in the ra
q08  yes          1 yes  no      yes     ok         How do I calculate the maximum number of chunks that fit in 
q09  yes          1 yes  no      yes     ok         Which retriever finds an exact error code like E-4021?
q10  yes          1 yes  no      yes     ok         A PDF was edited this morning and users still get the old an
q14  yes          1 yes  no      yes     ok         How many multiply-adds does exact brute-force search need pe
q15  yes          1 yes  no      yes     ok         Why must permission filtering be pre-filtering rather than p
q16  yes          1 yes  no      yes     ok         Which Azure service gives layout-aware parsing of tables and
q17  yes          1 yes  no      yes     ok         Why does BM25 give a long document a lower score for the sam

```
