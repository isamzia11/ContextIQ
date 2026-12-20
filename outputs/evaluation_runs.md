# Raw evaluation runs

Captured 2026-12-20 on macOS, Python 3.11.18, pypdf 7.2.0, scikit-learn 1.9.1, numpy 2.4.6.
Each experiment was made by editing ONE constant in rag.py, running `python eval.py`, then restoring rag.py.

```text
### Baseline, 13 starter questions
Golden questions: 13 (10 answerable, 3 unanswerable)
Config: CHUNK_WORDS=150 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.5 chunks=113
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.87, 'abstained_correctly': '3/3', 'answered_when_answerable': '10/10'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '3/3', 'answered_when_answerable': '10/10'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.9, 'abstained_correctly': '3/3', 'answered_when_answerable': '10/10'}
### Baseline, 18 questions
Golden questions: 18 (14 answerable, 4 unanswerable)
Config: CHUNK_WORDS=150 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.5 chunks=113
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.929, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
### Experiment 1: CHUNK_WORDS=80
Golden questions: 18 (14 answerable, 4 unanswerable)
Config: CHUNK_WORDS=80 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.5 chunks=214
{'mode': 'bm25', 'recall@5': 0.929, 'mrr': 0.893, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 0.911, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
### Experiment 2: MIN_COVERAGE=0.8
Golden questions: 18 (14 answerable, 4 unanswerable)
Config: CHUNK_WORDS=150 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.8 chunks=113
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '4/4', 'answered_when_answerable': '6/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '4/4', 'answered_when_answerable': '5/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.929, 'abstained_correctly': '4/4', 'answered_when_answerable': '6/14'}
### Restored baseline
Golden questions: 18 (14 answerable, 4 unanswerable)
Config: CHUNK_WORDS=150 OVERLAP=20 LSA_DIMENSIONS=64 MIN_COVERAGE=0.5 chunks=113
{'mode': 'bm25', 'recall@5': 1.0, 'mrr': 0.907, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'vector', 'recall@5': 1.0, 'mrr': 1.0, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
{'mode': 'hybrid', 'recall@5': 1.0, 'mrr': 0.929, 'abstained_correctly': '3/4', 'answered_when_answerable': '14/14'}
```
