"""Compare keyword coverage across different top_k values."""

import argparse
from pathlib import Path

from documind.ingestion.embedder import SentenceTransformerEmbedder
from documind.ingestion.storage import ChromaVectorStore
from documind.retrieval.retriever import Retriever
from evals.run_eval import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--top-k-values", default="4,6,8,10",
        help="Comma-separated top_k values to compare.",
    )
    args = parser.parse_args()

    top_k_values = sorted(
        {int(value.strip()) for value in args.top_k_values.split(",")}
    )
    if not top_k_values or any(k < 1 or k > 20 for k in top_k_values):
        raise SystemExit("Every top_k value must be between 1 and 20.")

    cases = load_dataset(args.dataset)
    max_k = max(top_k_values)

    store = ChromaVectorStore()
    if store.count() == 0:
        raise SystemExit("Empty store: ingest the eval document first.")

    retriever = Retriever(
        embedder=SentenceTransformerEmbedder(),
        store=store,
        top_k=max_k,
        threshold=0.0,
    )

    results = []
    for case in cases:
        result = retriever.retrieve(case.question, top_k=max_k)
        results.append((case, result))

    print(f"Store chunks: {store.count()} | Questions: {len(cases)}")
    print(f"Comparing top_k values: {top_k_values}")

    answerable = [(case, result) for case, result in results if case.answerable]
    unanswerable = [(case, result) for case, result in results if not case.answerable]

    print("\nANSWERABLE QUESTIONS")
    print("top_k | all keywords found | partial keyword coverage")
    for k in top_k_values:
        complete = 0
        total_keywords = 0
        found_keywords = 0

        for case, result in answerable:
            text = " ".join(chunk.text for chunk in result.chunks[:k]).lower()
            found = [
                keyword.lower() in text
                for keyword in case.expected_keywords
            ]
            if found and all(found):
                complete += 1
            total_keywords += len(found)
            found_keywords += sum(found)

        recall = found_keywords / max(1, total_keywords)
        print(
            f"{k:>5} | {complete}/{len(answerable)}"
            f"{'':<13} | {recall:.1%}"
        )

    print("\nUNANSWERABLE QUESTIONS")
    print("These scores show retrieval similarity, not proof of false evidence.")
    for case, result in unanswerable:
        print(
            f"{case.id}: best_score={result.best_score or 0.0:.3f}"
        )


if __name__ == "__main__":
    main()
