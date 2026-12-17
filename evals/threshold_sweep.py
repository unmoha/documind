"""Per-question retrieval scores and a threshold sweep (use the dev set only)."""

import argparse
from pathlib import Path

from documind.ingestion.embedder import SentenceTransformerEmbedder
from documind.ingestion.storage import ChromaVectorStore
from documind.retrieval.retriever import Retriever
from evals.run_eval import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()

    store = ChromaVectorStore()
    if store.count() == 0:
        raise SystemExit("Empty store: ingest the eval document first.")
    retriever = Retriever(
        embedder=SentenceTransformerEmbedder(), store=store, threshold=0.0
    )

    rows = []
    for case in load_dataset(args.dataset):
        result = retriever.retrieve(case.question)
        text = " ".join(c.text for c in result.chunks).lower()
        found = [kw.lower() in text for kw in case.expected_keywords]
        rows.append(
            (
                case.id,
                case.answerable,
                result.best_score or 0.0,
                (all(found) if found else None),
                case.question[:70],
            )
        )

    print(f"store chunks: {store.count()} | questions: {len(rows)}\n")
    print("id    answerable  best_score  keywords_in_top_k  question")
    for qid, ans, score, kw, q in sorted(rows, key=lambda r: -r[2]):
        print(f"{qid:<5} {str(ans):<11} {score:>10.3f}  {str(kw):<17}  {q}")

    answerable = [r for r in rows if r[1]]
    unanswerable = [r for r in rows if not r[1]]
    print("\nthreshold | answerable kept | unanswerable refused")
    for i in range(30, 91, 5):
        t = i / 100
        kept = sum(r[2] >= t for r in answerable) / max(1, len(answerable))
        refused = sum(r[2] < t for r in unanswerable) / max(1, len(unanswerable))
        print(f"{t:>9.2f} | {kept:>15.0%} | {refused:>20.0%}")


if __name__ == "__main__":
    main()
