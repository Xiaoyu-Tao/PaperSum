from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import ScholarSumSettings
from .kg_adapter import KGReasoningAdapter
from .llm import OpenAICompatClient
from .reference_retrieval import ReferenceRetriever
from .student import StudentModule
from .teacher import TeacherModule


@dataclass(slots=True)
class ScholarSumResult:
    summary: str
    accepted: bool
    iterations: int
    teacher_scores: list[float] = field(default_factory=list)
    feedback_history: list[str] = field(default_factory=list)
    retrieval_queries: list[str] = field(default_factory=list)
    draft_history: list[str] = field(default_factory=list)
    student_history: list[str] = field(default_factory=list)


class ScholarSumPipeline:
    def __init__(self, settings: ScholarSumSettings) -> None:
        self.settings = settings
        self.llm_client = OpenAICompatClient(settings.model)
        self.reference_retriever = ReferenceRetriever(
            self.llm_client,
            embedding_model=settings.model.embedding_model,
            batch_size=settings.reference_index_batch_size,
        )
        self.graph_adapter = KGReasoningAdapter(settings, self.llm_client)
        self.student = StudentModule(self.graph_adapter, self.llm_client, settings)
        self.teacher = TeacherModule(self.llm_client, settings, self.reference_retriever)

    @classmethod
    def from_env(cls, working_dir: str | Path | None = None) -> "ScholarSumPipeline":
        return cls(ScholarSumSettings.from_env(working_dir=working_dir))

    def summarize(
        self,
        document: str,
        *,
        paper_id: str = "",
        title: str = "",
        reference_corpus_path: str | Path | None = None,
        reference_index_dir: str | Path | None = None,
    ) -> ScholarSumResult:
        self.student.build_index(document)

        feedback: str | None = None
        seed_summary: str | None = None
        teacher_scores: list[float] = []
        feedback_history: list[str] = []
        retrieval_queries: list[str] = []
        draft_history: list[str] = []
        student_history: list[str] = []

        latest_summary = ""
        for iteration in range(1, self.settings.max_iterations + 1):
            student_output = self.student.generate_summary(
                document,
                title=title,
                feedback=feedback,
                seed_summary=seed_summary,
            )
            latest_summary = student_output.summary

            draft_history.append(student_output.draft)
            student_history.append(student_output.summary)
            retrieval_queries.append(student_output.retrieval_query)

            teacher_decision = self.teacher.review(
                document,
                student_output.summary,
                paper_id=paper_id,
                reference_corpus_path=reference_corpus_path,
                reference_index_dir=reference_index_dir,
                title=title,
            )
            teacher_scores.append(teacher_decision.normalized_score)
            feedback_history.append(teacher_decision.feedback)

            if teacher_decision.final_summary:
                return ScholarSumResult(
                    summary=teacher_decision.final_summary,
                    accepted=True,
                    iterations=iteration,
                    teacher_scores=teacher_scores,
                    feedback_history=feedback_history,
                    retrieval_queries=retrieval_queries,
                    draft_history=draft_history,
                    student_history=student_history,
                )

            feedback = teacher_decision.feedback
            seed_summary = teacher_decision.candidate_summary

        return ScholarSumResult(
            summary=latest_summary,
            accepted=False,
            iterations=self.settings.max_iterations,
            teacher_scores=teacher_scores,
            feedback_history=feedback_history,
            retrieval_queries=retrieval_queries,
            draft_history=draft_history,
            student_history=student_history,
        )
