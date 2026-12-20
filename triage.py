# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Failure triage: for every answerable golden question, find the stage that fails.

Two yes/no checks (day3.pdf p.8, Figure 5.2) place a failure in one stage:
  1. Is an answer page anywhere in the parsed chunks?   no -> INGESTION
  2. Is an answer page in the hybrid top 5?             no -> RETRIEVAL
  3. Otherwise, does the (non-abstaining) answer cite at least one answer page?
                                                        no -> GENERATION (answer selection)
The "[S1] ok" column also shows whether the FIRST citation is an answer page;
"rank" is the position of the first answer-page chunk in the full ranking.
This script only reports. It never changes rag.py.

Run:  python triage.py            (hybrid, the default mode)
      python triage.py bm25
"""
import sys

import rag
from eval import load_golden


def chunk_page(chunk_index: int) -> tuple:
    chunk = rag.CHUNKS[chunk_index]
    return (chunk["source"], chunk["page"])


def full_rank(question: str, scope: list[str], mode: str, wanted: set) -> int | None:
    """Rank of the first answer-page chunk among all ranked candidates (not only the top 5)."""
    ranking = rag.search(question, scope, mode, k=len(rag.CHUNKS))
    for rank, chunk_index in enumerate(ranking, start=1):
        if chunk_page(chunk_index) in wanted:
            return rank
    return None


def diagnose(record: dict, mode: str) -> dict:
    wanted = set()
    for source, page in record["pages"]:
        wanted.add((source, page))

    # Check 1: ingestion. Does any chunk come from an answer page?
    in_chunks = False
    for chunk in rag.CHUNKS:
        if (chunk["source"], chunk["page"]) in wanted:
            in_chunks = True
            break

    # Check 2: retrieval. Where does the first answer page rank?
    rank = full_rank(record["question"], record["scope"], mode, wanted)
    in_top5 = rank is not None and rank <= 5

    # Check 3: answer selection. Which pages does the answer cite?
    result = rag.answer(record["question"], record["scope"], mode)
    first_citation_ok = False
    any_citation_ok = False
    if not result["abstained"]:
        cited = rag.search(record["question"], record["scope"], mode, rag.ANSWER_HITS)
        first_citation_ok = chunk_page(cited[0]) in wanted
        for chunk_index in cited:
            if chunk_page(chunk_index) in wanted:
                any_citation_ok = True

    if not in_chunks:
        stage = "INGESTION"
    elif not in_top5:
        stage = "RETRIEVAL"
    elif result["abstained"] or not any_citation_ok:
        stage = "GENERATION"
    else:
        stage = "ok"

    return {"in_chunks": in_chunks, "rank": rank, "in_top5": in_top5,
            "abstained": result["abstained"], "s1_correct": first_citation_ok, "stage": stage}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "hybrid"
    try:
        rag.require_index()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"Triage mode: {mode}")
    print(f"{'id':4} {'in chunks':9} {'rank':>4} {'top5':4} {'abstain':7} {'[S1] ok':7} {'stage':10} question")
    for record in load_golden():
        if not record["pages"]:
            continue
        d = diagnose(record, mode)
        rank_text = str(d["rank"]) if d["rank"] is not None else "-"
        print(f"{record['id']:4} {'yes' if d['in_chunks'] else 'no':9} {rank_text:>4} "
              f"{'yes' if d['in_top5'] else 'no':4} {'yes' if d['abstained'] else 'no':7} "
              f"{'yes' if d['s1_correct'] else 'no':7} {d['stage']:10} {record['question'][:60]}")


if __name__ == "__main__":
    main()
