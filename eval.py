# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Evaluate BM25, vector and hybrid retrieval on the golden set.

Metrics (same definitions as the assignment's starter eval.py):
  Recall@5  share of a question's answer pages found in the top 5 chunks,
            averaged over answerable questions.
  MRR       mean of 1 / rank of the first chunk from an answer page
            (0 if none in the top 5), over answerable questions.
  Abstained correctly
            unanswerable questions (empty "pages") for which answer() abstained.
  Answered when answerable (extra metric, not in the starter)
            answerable questions for which answer() did NOT abstain. Without it a
            stricter abstention threshold looks free, because the three metrics
            above never notice an answerable question being refused.

Run:  python eval.py                 (uses golden.json)
      python eval.py other_golden.json
"""
import json
import os
import sys

import rag

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.json")
REQUIRED_FIELDS = ["id", "question", "pages", "scope"]


def load_golden(path: str = GOLDEN_PATH) -> list[dict]:
    """Load golden.json and check every record has the fields eval needs."""
    with open(path, encoding="utf-8") as file:
        golden = json.load(file)
    seen_ids = set()
    for record in golden:
        for field in REQUIRED_FIELDS:
            if field not in record:
                raise ValueError(f"golden.json record {record} is missing '{field}'")
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate question id in golden.json: {record['id']}")
        seen_ids.add(record["id"])
    return golden


def first_relevant_rank(retrieved_pages: list[tuple], wanted_pages: set) -> int | None:
    """One-based rank of the first retrieved chunk that comes from an answer page."""
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in wanted_pages:
            return rank
    return None


def evaluate(mode: str, golden: list[dict], k: int = 5) -> dict:
    recalls = []
    reciprocal_ranks = []
    abstained_ok = 0
    unanswerable = 0
    answered_ok = 0

    for record in golden:
        if not record["pages"]:  # unanswerable: the assistant must abstain
            unanswerable += 1
            result = rag.answer(record["question"], record["scope"], mode)
            if result["abstained"]:
                abstained_ok += 1
            continue

        wanted = set()
        for source, page in record["pages"]:
            wanted.add((source, page))

        hits = rag.search(record["question"], record["scope"], mode, k)
        retrieved = []
        for chunk_index in hits:
            chunk = rag.CHUNKS[chunk_index]
            retrieved.append((chunk["source"], chunk["page"]))

        if not rag.answer(record["question"], record["scope"], mode)["abstained"]:
            answered_ok += 1

        found = wanted & set(retrieved)
        recalls.append(len(found) / len(wanted))

        rank = first_relevant_rank(retrieved, wanted)
        if rank is None:
            reciprocal_ranks.append(0.0)
        else:
            reciprocal_ranks.append(1 / rank)

    return {
        "mode": mode,
        "recall@5": round(sum(recalls) / len(recalls), 3),
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 3),
        "abstained_correctly": f"{abstained_ok}/{unanswerable}",
        "answered_when_answerable": f"{answered_ok}/{len(recalls)}",
    }


def main() -> None:
    try:
        rag.require_index()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    if len(sys.argv) > 1:
        golden = load_golden(sys.argv[1])
    else:
        golden = load_golden()
    answerable = 0
    for record in golden:
        if record["pages"]:
            answerable += 1
    print(f"Golden questions: {len(golden)} ({answerable} answerable, "
          f"{len(golden) - answerable} unanswerable)")
    print(f"Config: CHUNK_WORDS={rag.CHUNK_WORDS} OVERLAP={rag.OVERLAP} "
          f"LSA_DIMENSIONS={rag.LSA_DIMENSIONS} MIN_COVERAGE={rag.MIN_COVERAGE} "
          f"chunks={len(rag.CHUNKS)}")
    for mode in ["bm25", "vector", "hybrid"]:
        print(evaluate(mode, golden))


if __name__ == "__main__":
    main()
