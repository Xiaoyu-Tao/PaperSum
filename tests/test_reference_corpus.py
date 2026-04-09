from scholarsum.reference_corpus import (
    ReferenceCorpusRecord,
    normalize_reference_text,
    split_indices,
    split_reference_records,
)


def test_split_indices_produces_disjoint_reference_and_eval_sets() -> None:
    reference_indices, evaluation_indices = split_indices(10, 0.3, 42)

    assert len(reference_indices) == 3
    assert len(evaluation_indices) == 7
    assert set(reference_indices).isdisjoint(evaluation_indices)
    assert sorted(reference_indices + evaluation_indices) == list(range(10))


def test_split_reference_records_keeps_expected_sizes() -> None:
    records = [
        ReferenceCorpusRecord(
            paper_id=f"paper-{index}",
            title=f"Title {index}",
            abstract=f"Abstract {index}",
        )
        for index in range(10)
    ]

    references, evaluation = split_reference_records(records, 0.3, 42)

    assert len(references) == 3
    assert len(evaluation) == 7


def test_normalize_reference_text_collapses_case_and_space() -> None:
    assert normalize_reference_text("  Graph   SUMMARIZATION  ") == "graph summarization"
