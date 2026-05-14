from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from .llm import OpenAICompatClient

from .reference_corpus import (
    ReferenceCorpusRecord,
    load_reference_records,
    normalize_reference_text,
    sample_reference_records,
)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


@dataclass(slots=True)
class ReferenceAbstract:
    paper_id: str
    title: str
    abstract: str
    score: float


@dataclass(slots=True)
class ReferenceIndexPaths:
    root: Path
    manifest: Path
    records: Path
    vectors: Path


class ReferenceRetriever:
    def __init__(
        self,
        llm_client: OpenAICompatClient | None = None,
        *,
        embedding_model: str | None = None,
        max_query_chars: int = 6000,
        batch_size: int = 64,
    ) -> None:
        self.llm_client = llm_client
        self.embedding_model = embedding_model
        self.max_query_chars = max_query_chars
        self.batch_size = batch_size
        if self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        self._cache: dict[Path, tuple[list[ReferenceCorpusRecord], np.ndarray]] = {}

    def build_index(
        self,
        corpus_path: str | Path,
        index_dir: str | Path | None = None,
        *,
        force: bool = False,
        sample_ratio: float | None = None,
        sample_seed: int = 42,
    ) -> Path:
        embedding_client = self._require_llm_client()
        corpus_path = Path(corpus_path)
        index_paths = self._resolve_index_paths(corpus_path, index_dir, sample_ratio, sample_seed)

        if (
            not force
            and self._index_exists(index_paths)
            and self._manifest_matches_request(index_paths, corpus_path, sample_ratio, sample_seed)
        ):
            return index_paths.root

        indexed_records = load_reference_records(corpus_path)
        if sample_ratio is not None and len(indexed_records) > 1:
            indexed_records = sample_reference_records(indexed_records, sample_ratio, sample_seed)
        if not indexed_records:
            raise ValueError(f"No reference abstracts with non-empty text were found in {corpus_path}.")

        embeddings: list[np.ndarray] = []
        for start in range(0, len(indexed_records), self.batch_size):
            batch = indexed_records[start : start + self.batch_size]
            texts = [record.to_embedding_text() for record in batch]
            batch_embeddings = embedding_client.embed(
                texts,
                model=self.embedding_model,
            ).astype(np.float32)
            embeddings.append(_normalize_rows(batch_embeddings))

        matrix = np.vstack(embeddings) if embeddings else np.empty((0, 0), dtype=np.float32)

        index_paths.root.mkdir(parents=True, exist_ok=True)
        np.save(index_paths.vectors, matrix)
        index_paths.records.write_text(
            json.dumps([record.to_dict() for record in indexed_records], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        index_paths.manifest.write_text(
            json.dumps(
                {
                    "corpus_path": str(corpus_path.resolve()),
                    "embedding_model": self.embedding_model,
                    "records": len(indexed_records),
                    "dimension": int(matrix.shape[1]) if matrix.size else 0,
                    "sample_ratio": sample_ratio,
                    "sample_seed": sample_seed if sample_ratio is not None else None,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self._cache[index_paths.root.resolve()] = (indexed_records, matrix)
        return index_paths.root

    def retrieve(
        self,
        query_text: str,
        *,
        corpus_path: str | Path | None = None,
        index_dir: str | Path | None = None,
        top_k: int = 5,
        force_rebuild: bool = False,
        sample_ratio: float | None = None,
        sample_seed: int = 42,
        exclude_paper_ids: Iterable[str] | None = None,
        exclude_titles: Iterable[str] | None = None,
    ) -> list[ReferenceAbstract]:
        if top_k <= 0:
            return []

        query = query_text[: self.max_query_chars].strip()
        if not query:
            return []

        if corpus_path is None and index_dir is None:
            raise ValueError("Either corpus_path or index_dir must be provided for reference retrieval.")

        if corpus_path is not None:
            index_paths = self._resolve_index_paths(Path(corpus_path), index_dir, sample_ratio, sample_seed)
            should_rebuild = (
                force_rebuild
                or not self._index_exists(index_paths)
                or not self._manifest_matches_request(index_paths, Path(corpus_path), sample_ratio, sample_seed)
            )
            if should_rebuild:
                self.build_index(
                    corpus_path,
                    index_paths.root,
                    force=force_rebuild,
                    sample_ratio=sample_ratio,
                    sample_seed=sample_seed,
                )
        else:
            if index_dir is None:
                raise ValueError("index_dir must be provided when corpus_path is omitted.")
            root = Path(index_dir)
            index_paths = ReferenceIndexPaths(
                root=root,
                manifest=root / "manifest.json",
                records=root / "records.json",
                vectors=root / "vectors.npy",
            )
            if not self._index_exists(index_paths):
                raise FileNotFoundError(f"Reference index not found at {root}.")

        indexed_records, matrix = self._load_index(index_paths.root)
        if matrix.size == 0:
            return []

        embedding_client = self._require_llm_client()
        query_vector = embedding_client.embed([query], model=self.embedding_model)[0].astype(np.float32)
        scores = matrix @ _normalize_vector(query_vector)
        ranked_indices = np.argsort(scores)[::-1]
        excluded_ids = {
            paper_id.strip()
            for paper_id in (exclude_paper_ids or [])
            if paper_id and paper_id.strip()
        }
        excluded_titles = {
            normalize_reference_text(title)
            for title in (exclude_titles or [])
            if title and title.strip()
        }

        results: list[ReferenceAbstract] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            record = indexed_records[int(idx)]
            if record.paper_id in excluded_ids:
                continue
            if record.normalized_title in excluded_titles:
                continue
            results.append(
                ReferenceAbstract(
                    paper_id=record.paper_id,
                    title=record.title,
                    abstract=record.abstract,
                    score=score,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def format_for_prompt(self, references: list[ReferenceAbstract]) -> str:
        if not references:
            return "N/A"

        blocks = []
        for ref in references:
            blocks.append(
                f"[Score {ref.score:.3f}] Title: {ref.title or 'Untitled'}\nAbstract: {ref.abstract}"
            )
        return "\n\n".join(blocks)

    def _require_llm_client(self) -> OpenAICompatClient:
        if self.llm_client is None:
            raise ValueError("ReferenceRetriever requires an embedding-capable llm_client for indexing and retrieval.")
        return self.llm_client

    def _resolve_index_paths(
        self,
        corpus_path: Path,
        index_dir: str | Path | None,
        sample_ratio: float | None,
        sample_seed: int,
    ) -> ReferenceIndexPaths:
        if index_dir is not None:
            root = Path(index_dir)
        elif sample_ratio is None:
            root = corpus_path.parent / f"{corpus_path.stem}_index"
        else:
            ratio_tag = _ratio_tag(sample_ratio)
            root = corpus_path.parent / f"{corpus_path.stem}_r{ratio_tag}_s{sample_seed}_index"
        return ReferenceIndexPaths(
            root=root,
            manifest=root / "manifest.json",
            records=root / "records.json",
            vectors=root / "vectors.npy",
        )

    def _index_exists(self, index_paths: ReferenceIndexPaths) -> bool:
        return (
            index_paths.manifest.exists()
            and index_paths.records.exists()
            and index_paths.vectors.exists()
        )

    def _manifest_matches_request(
        self,
        index_paths: ReferenceIndexPaths,
        corpus_path: Path,
        sample_ratio: float | None,
        sample_seed: int,
    ) -> bool:
        try:
            manifest = json.loads(index_paths.manifest.read_text(encoding="utf-8"))
        except Exception:
            return False

        requested_corpus = str(corpus_path.resolve())
        if str(manifest.get("corpus_path", "")) != requested_corpus:
            return False
        if manifest.get("embedding_model") != self.embedding_model:
            return False
        if manifest.get("sample_ratio") != sample_ratio:
            return False
        expected_seed = sample_seed if sample_ratio is not None else None
        if manifest.get("sample_seed") != expected_seed:
            return False
        return True

    def _load_index(self, index_dir: str | Path) -> tuple[list[ReferenceCorpusRecord], np.ndarray]:
        root = Path(index_dir).resolve()
        cached = self._cache.get(root)
        if cached is not None:
            return cached

        records_path = root / "records.json"
        vectors_path = root / "vectors.npy"
        indexed_records = [
            ReferenceCorpusRecord(
                paper_id=str(record["paper_id"]),
                title=str(record["title"]),
                abstract=str(record["abstract"]),
            )
            for record in json.loads(records_path.read_text(encoding="utf-8"))
        ]
        matrix = np.load(vectors_path).astype(np.float32)
        self._cache[root] = (indexed_records, matrix)
        return indexed_records, matrix


def _ratio_tag(sample_ratio: float) -> str:
    if not 0.0 < sample_ratio < 1.0:
        raise ValueError("sample_ratio must be between 0 and 1.")
    return f"{sample_ratio:.3f}".rstrip("0").rstrip(".").replace(".", "p")
