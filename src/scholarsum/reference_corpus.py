from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator


def normalize_reference_text(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(slots=True)
class ReferenceCorpusRecord:
    paper_id: str
    title: str
    abstract: str

    @classmethod
    def from_mapping(cls, record: dict, fallback_id: int) -> "ReferenceCorpusRecord":
        return cls(
            paper_id=str(record.get("id", fallback_id)),
            title=str(record.get("title", "")).strip(),
            abstract=str(record.get("abstract", "")).strip(),
        )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @property
    def normalized_title(self) -> str:
        return normalize_reference_text(self.title)

    def to_embedding_text(self) -> str:
        return f"{self.title}\n{self.abstract}".strip()


def split_indices(length: int, sample_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    if length < 0:
        raise ValueError("length must be non-negative.")
    if not 0.0 < sample_ratio < 1.0:
        raise ValueError("sample_ratio must be between 0 and 1.")
    if length == 0:
        return [], []
    if length == 1:
        return [], [0]

    indices = list(range(length))
    random.Random(seed).shuffle(indices)

    reference_count = int(round(length * sample_ratio))
    reference_count = max(1, min(length - 1, reference_count))
    reference_indices = sorted(indices[:reference_count])
    evaluation_indices = sorted(indices[reference_count:])
    return reference_indices, evaluation_indices


def split_reference_records(
    records: list[ReferenceCorpusRecord],
    sample_ratio: float,
    seed: int,
) -> tuple[list[ReferenceCorpusRecord], list[ReferenceCorpusRecord]]:
    reference_indices, evaluation_indices = split_indices(len(records), sample_ratio, seed)
    references = [records[index] for index in reference_indices]
    evaluation = [records[index] for index in evaluation_indices]
    return references, evaluation


def sample_reference_records(
    records: list[ReferenceCorpusRecord],
    sample_ratio: float,
    seed: int,
) -> list[ReferenceCorpusRecord]:
    references, _ = split_reference_records(records, sample_ratio, seed)
    return references


def load_reference_records(corpus_path: str | Path) -> list[ReferenceCorpusRecord]:
    records: list[ReferenceCorpusRecord] = []
    for index, record in enumerate(iter_reference_mappings(corpus_path)):
        reference = ReferenceCorpusRecord.from_mapping(record, fallback_id=index)
        if reference.abstract:
            records.append(reference)
    return records


def write_reference_records(records: list[ReferenceCorpusRecord], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    return output_path


def iter_reference_mappings(corpus_path: str | Path) -> Iterator[dict]:
    path = Path(corpus_path)
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
        return
    if isinstance(data, dict):
        for key in ("data", "records", "papers", "items"):
            value = data.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield item
                return
    raise ValueError(f"Unsupported reference corpus format: {path}")
