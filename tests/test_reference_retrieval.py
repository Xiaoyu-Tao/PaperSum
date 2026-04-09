import json

import numpy as np

from scholarsum.reference_retrieval import ReferenceRetriever


def test_format_for_prompt_handles_empty() -> None:
    retriever = ReferenceRetriever()
    assert retriever.format_for_prompt([]) == "N/A"


class DummyEmbeddingClient:
    def embed(self, texts: list[str], *, model: str | None = None) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    lowered.count("graph"),
                    lowered.count("summary"),
                    lowered.count("protein"),
                ]
            )
        return np.array(vectors, dtype=np.float32)


def test_reference_index_build_and_retrieve(tmp_path) -> None:
    corpus_path = tmp_path / "references.jsonl"
    corpus_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "paper-1",
                        "title": "Graph-based Scientific Summarization",
                        "abstract": "Graph summarization improves abstract generation.",
                    }
                ),
                json.dumps(
                    {
                        "id": "paper-2",
                        "title": "Protein Folding with Transformers",
                        "abstract": "Protein structure prediction with sequence models.",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    retriever = ReferenceRetriever(DummyEmbeddingClient(), embedding_model="dummy", batch_size=2)
    index_dir = tmp_path / "reference_index"
    retriever.build_index(corpus_path, index_dir=index_dir)

    results = retriever.retrieve(
        "graph summary for scientific papers",
        index_dir=index_dir,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].paper_id == "paper-1"


def test_reference_retrieval_excludes_current_paper(tmp_path) -> None:
    corpus_path = tmp_path / "references.jsonl"
    corpus_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "paper-1",
                        "title": "Graph-based Scientific Summarization",
                        "abstract": "Graph summary methods for scientific papers.",
                    }
                ),
                json.dumps(
                    {
                        "id": "paper-2",
                        "title": "Graph Benchmarks for Summarization",
                        "abstract": "Graph benchmark data for summary evaluation.",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    retriever = ReferenceRetriever(DummyEmbeddingClient(), embedding_model="dummy", batch_size=2)
    index_dir = tmp_path / "reference_index"
    retriever.build_index(corpus_path, index_dir=index_dir)

    results = retriever.retrieve(
        "graph summary for scientific papers",
        index_dir=index_dir,
        top_k=1,
        exclude_paper_ids=["paper-1"],
        exclude_titles=["Graph-based Scientific Summarization"],
    )

    assert len(results) == 1
    assert results[0].paper_id == "paper-2"
