from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import ScholarSumSettings
from .llm import OpenAICompatClient
from .prompts import (
    MINOR_REVISION_TEMPLATE,
    MODERATE_REVISION_TEMPLATE,
    TEACHER_SYSTEM_PROMPT,
    build_teacher_prompt,
)
from .reference_retrieval import ReferenceAbstract, ReferenceRetriever


SCORE_PATTERN = re.compile(r"Precision Score:\s*(\d{1,3})", re.IGNORECASE)


def truncate_text(text: str, max_chars: int = 12000) -> str:
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[:max_chars].rstrip() + "\n...[truncated for evaluation]"


def parse_precision_score(response: str) -> int:
    match = SCORE_PATTERN.search(response)
    if not match:
        return 0
    score = int(match.group(1))
    return max(0, min(score, 100))


def extract_improvement_suggestions(response: str) -> str:
    suggestions = []
    for line in response.splitlines():
        stripped = line.strip()
        if stripped.startswith("-"):
            suggestions.append(stripped)
    if suggestions:
        return "\n".join(suggestions)
    return response.strip()


@dataclass(slots=True)
class TeacherDecision:
    raw_score: int
    normalized_score: float
    decision: str
    feedback: str
    critique: str
    candidate_summary: str
    final_summary: str | None = None
    references: list[ReferenceAbstract] = field(default_factory=list)


class TeacherModule:
    def __init__(
        self,
        llm_client: OpenAICompatClient,
        settings: ScholarSumSettings,
        reference_retriever: ReferenceRetriever | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings
        self.reference_retriever = reference_retriever or ReferenceRetriever(
            llm_client,
            embedding_model=settings.model.embedding_model,
            batch_size=settings.reference_index_batch_size,
        )

    def review(
        self,
        document: str,
        summary: str,
        *,
        paper_id: str = "",
        reference_corpus_path: str | Path | None = None,
        reference_index_dir: str | Path | None = None,
        title: str = "",
    ) -> TeacherDecision:
        references = self._retrieve_references(
            document,
            paper_id,
            reference_corpus_path,
            reference_index_dir,
            title=title,
        )
        references_prompt = self.reference_retriever.format_for_prompt(references)
        candidate = summary.strip()
        critique = ""
        feedback = ""
        raw_score = 0
        normalized_score = 0.0

        for moderate_round in range(self.settings.moderate_revision_rounds + 1):
            critique = self.llm_client.complete(
                build_teacher_prompt(candidate, truncate_text(document), references_prompt),
                model=self.settings.model.teacher_model,
                system_prompt=TEACHER_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=1024,
            )
            raw_score = parse_precision_score(critique)
            normalized_score = raw_score / 100.0
            feedback = extract_improvement_suggestions(critique)

            if normalized_score >= self.settings.minor_revision_threshold:
                final_summary = self.llm_client.complete(
                    MINOR_REVISION_TEMPLATE.format(summary=candidate, feedback=feedback),
                    model=self.settings.model.teacher_model,
                    temperature=0.2,
                ).strip()
                return TeacherDecision(
                    raw_score=raw_score,
                    normalized_score=normalized_score,
                    decision="accept_minor",
                    feedback=feedback,
                    critique=critique,
                    candidate_summary=candidate,
                    final_summary=final_summary,
                    references=references,
                )

            if normalized_score < self.settings.major_revision_threshold:
                return TeacherDecision(
                    raw_score=raw_score,
                    normalized_score=normalized_score,
                    decision="request_major",
                    feedback=feedback,
                    critique=critique,
                    candidate_summary=candidate,
                    references=references,
                )

            if moderate_round >= self.settings.moderate_revision_rounds:
                return TeacherDecision(
                    raw_score=raw_score,
                    normalized_score=normalized_score,
                    decision="request_major",
                    feedback=feedback,
                    critique=critique,
                    candidate_summary=candidate,
                    references=references,
                )

            candidate = self.llm_client.complete(
                MODERATE_REVISION_TEMPLATE.format(summary=candidate, feedback=feedback),
                model=self.settings.model.teacher_model,
                temperature=0.2,
            ).strip()

        return TeacherDecision(
            raw_score=raw_score,
            normalized_score=normalized_score,
            decision="request_major",
            feedback=feedback,
            critique=critique,
            candidate_summary=candidate,
            references=references,
        )

    def _retrieve_references(
        self,
        document: str,
        paper_id: str,
        reference_corpus_path: str | Path | None,
        reference_index_dir: str | Path | None,
        *,
        title: str = "",
    ) -> list[ReferenceAbstract]:
        if reference_corpus_path is None and reference_index_dir is None:
            return []
        query_text = f"{title}\n{document}" if title else document
        sample_ratio = self.settings.reference_sample_ratio
        return self.reference_retriever.retrieve(
            query_text,
            corpus_path=reference_corpus_path,
            index_dir=reference_index_dir,
            top_k=self.settings.reference_top_k,
            sample_ratio=None if sample_ratio >= 1.0 else sample_ratio,
            sample_seed=self.settings.reference_sample_seed,
            exclude_paper_ids=[paper_id] if paper_id else None,
            exclude_titles=[title] if title else None,
        )
