"""Unit tests for the DocuMind evaluation harness."""

from documind.generation.generator import AnswerGenerator
from documind.generation.llm import FakeLLMClient
from documind.generation.prompts import REFUSAL_MESSAGE
from documind.ingestion.embedder import FakeEmbedder
from documind.ingestion.storage import ChromaVectorStore
from documind.retrieval.retriever import Retriever
from evals import run_eval
from evals.run_eval import EvalCase, load_dataset, main, run_evaluation


def test_load_default_dataset():
    cases = load_dataset()
    assert len(cases) >= 4
    assert any(c.answerable for c in cases)
    assert any(not c.answerable for c in cases)


def test_run_evaluation_computes_metrics(tmp_path):
    emb = FakeEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path)
    text = "DocuMind targets 90% retrieval hit rate using ChromaDB."
    store.collection.upsert(
        ids=["h1_0"],
        documents=[text],
        metadatas=[
            {
                "filename": "SPEC.md",
                "page_number": 1,
                "chunk_index": 0,
                "file_hash": "h1",
                "document_id": "h1",
            }
        ],
        embeddings=emb.embed_documents([text]),
    )

    cases = [
        EvalCase(
            id="hit",
            question=text,
            expected_filename="SPEC.md",
            expected_keywords=["90%", "ChromaDB"],
            answerable=True,
        ),
        EvalCase(
            id="miss",
            question="completely unrelated quantum banana recipe",
            answerable=False,
        ),
    ]

    retriever = Retriever(embedder=emb, store=store, top_k=2, threshold=0.95)
    generator = AnswerGenerator(llm=FakeLLMClient("Hit rate is 90% [1]."))
    report = run_evaluation(cases=cases, retriever=retriever, generator=generator)

    assert report.retrieval_hit_rate == 1.0
    assert report.keyword_recall == 1.0
    assert report.refusal_accuracy == 1.0
    assert report.citation_rate == 1.0
    assert (
        main(["--dataset", "evals/dataset.json"], embedder=emb, llm=FakeLLMClient())
        == 0
    )


def test_end_to_end_refusal_accuracy_counts_llm_refusal_despite_relevant_retrieval(
    tmp_path,
):
    emb = FakeEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path)
    text = "DocuMind uses ChromaDB for local vector storage."
    store.collection.upsert(
        ids=["h1_0"],
        documents=[text],
        metadatas=[
            {
                "filename": "SPEC.md",
                "page_number": 1,
                "chunk_index": 0,
                "file_hash": "h1",
                "document_id": "h1",
            }
        ],
        embeddings=emb.embed_documents([text]),
    )

    # Query matches stored chunk so retrieval considers context relevant,
    # while the case is unanswerable and the LLM refuses.
    cases = [
        EvalCase(
            id="unans_with_context",
            question=text,
            answerable=False,
        )
    ]

    retriever = Retriever(embedder=emb, store=store, top_k=2, threshold=0.95)

    no_gen_report = run_evaluation(cases=cases, retriever=retriever, generator=None)
    assert no_gen_report.refusal_accuracy == 0.0
    assert no_gen_report.end_to_end_refusal_accuracy == 0.0

    generator = AnswerGenerator(llm=FakeLLMClient(REFUSAL_MESSAGE))
    gen_report = run_evaluation(cases=cases, retriever=retriever, generator=generator)
    assert gen_report.refusal_accuracy == 0.0
    assert gen_report.end_to_end_refusal_accuracy == 1.0


def test_run_evaluation_passes_top_k_and_retrieves_once_per_case(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path)
    chunk_a = "DocuMind uses alpha keyword for primary indexing."
    chunk_b = "DocuMind uses beta keyword for secondary auditing."
    store.collection.upsert(
        ids=["h1_0", "h1_1"],
        documents=[chunk_a, chunk_b],
        metadatas=[
            {
                "filename": "SPEC.md",
                "page_number": 1,
                "chunk_index": 0,
                "file_hash": "h1",
                "document_id": "h1",
            },
            {
                "filename": "SPEC.md",
                "page_number": 1,
                "chunk_index": 1,
                "file_hash": "h1",
                "document_id": "h1",
            },
        ],
        embeddings=emb.embed_documents([chunk_a, chunk_b]),
    )

    cases = [
        EvalCase(
            id="hit",
            question=chunk_a,
            expected_filename="SPEC.md",
            expected_keywords=["alpha", "beta"],
            answerable=True,
        ),
        EvalCase(
            id="miss",
            question="completely unrelated quantum banana recipe",
            answerable=False,
        ),
    ]

    retriever = Retriever(embedder=emb, store=store, top_k=2, threshold=0.95)
    recorded_calls: list[tuple[str, int | None]] = []
    original_retrieve = retriever.retrieve

    def spy_retrieve(query: str, top_k: int | None = None):
        recorded_calls.append((query, top_k))
        return original_retrieve(query, top_k=top_k)

    monkeypatch.setattr(retriever, "retrieve", spy_retrieve)

    generator = AnswerGenerator(llm=FakeLLMClient("Uses alpha [1]."))
    report = run_evaluation(
        cases=cases, retriever=retriever, generator=generator, top_k=1
    )

    assert len(recorded_calls) == len(cases)
    assert recorded_calls == [(c.question, 1) for c in cases]
    assert report.keyword_recall == 0.5


def test_cli_top_k_and_end_to_end_refusal_output(tmp_path, monkeypatch, capsys):
    emb = FakeEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path)
    text = "DocuMind targets 90% retrieval hit rate."
    store.collection.upsert(
        ids=["h1_0"],
        documents=[text],
        metadatas=[
            {
                "filename": "SPEC.md",
                "page_number": 1,
                "chunk_index": 0,
                "file_hash": "h1",
                "document_id": "h1",
            }
        ],
        embeddings=emb.embed_documents([text]),
    )

    monkeypatch.setattr(run_eval, "ChromaVectorStore", lambda: store)

    captured_top_k: list[int | None] = []
    original_run_eval = run_eval.run_evaluation

    def spy_run_evaluation(*, cases, retriever, generator=None, top_k=None):
        captured_top_k.append(top_k)
        return original_run_eval(
            cases=cases, retriever=retriever, generator=generator, top_k=top_k
        )

    monkeypatch.setattr(run_eval, "run_evaluation", spy_run_evaluation)

    assert main(["--dataset", "evals/dataset.json", "--top-k", "1"], embedder=emb) == 0
    out_no_llm = capsys.readouterr().out
    assert "End-to-End Refusal:" not in out_no_llm
    assert "Citation Rate:" not in out_no_llm

    assert (
        main(
            ["--dataset", "evals/dataset.json", "--with-llm", "--top-k", "1"],
            embedder=emb,
            llm=FakeLLMClient(REFUSAL_MESSAGE),
        )
        == 0
    )
    out_with_llm = capsys.readouterr().out
    assert "End-to-End Refusal:" in out_with_llm
    assert "Citation Rate:" in out_with_llm
    assert captured_top_k == [1, 1]
