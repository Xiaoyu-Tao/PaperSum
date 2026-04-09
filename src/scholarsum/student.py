from __future__ import annotations

from dataclasses import dataclass

from .config import KEYWORD_QUERY_PRESETS, ScholarSumSettings
from .kg_adapter import KGReasoningAdapter
from .llm import OpenAICompatClient
from .prompts import GLOBAL_DRAFT_QUERY, build_grounding_query, build_keyword_prompt


FINAL_ANSWER_MARKERS = (
    "---Final Answer---",
    "Final Comprehensive Answer",
    "Final Answer:",
)


def extract_final_answer(raw_response: str) -> str:
    cleaned = raw_response.strip()
    for marker in FINAL_ANSWER_MARKERS:
        if marker in cleaned:
            cleaned = cleaned.split(marker)[-1].strip()
    return cleaned.strip("` \n")


@dataclass(slots=True)
class StudentOutput:
    draft: str
    summary: str
    retrieval_query: str


class StudentModule:
    def __init__(
        self,
        graph_adapter: KGReasoningAdapter,
        llm_client: OpenAICompatClient,
        settings: ScholarSumSettings,
    ) -> None:
        self.graph_adapter = graph_adapter
        self.llm_client = llm_client
        self.settings = settings

    def build_index(self, document: str) -> None:
        self.graph_adapter.index_document(document)

    def generate_summary(
        self,
        document: str,
        *,
        title: str = "",
        feedback: str | None = None,
        seed_summary: str | None = None,
    ) -> StudentOutput:
        draft = seed_summary.strip() if seed_summary else self._generate_global_draft()
        retrieval_query = self._build_retrieval_query(draft, feedback)
        refined = self.graph_adapter.query(
            build_grounding_query(draft, feedback),
            mode="think",
            retrieval_query=retrieval_query,
            paper_title=title,
        )
        return StudentOutput(
            draft=draft,
            summary=extract_final_answer(refined),
            retrieval_query=retrieval_query,
        )

    def _generate_global_draft(self) -> str:
        return self.graph_adapter.query(GLOBAL_DRAFT_QUERY, mode="global")

    def _build_retrieval_query(self, draft: str, feedback: str | None) -> str:
        strategy = self.settings.keyword_strategy
        if strategy in KEYWORD_QUERY_PRESETS:
            return KEYWORD_QUERY_PRESETS[strategy]

        response = self.llm_client.complete(
            build_keyword_prompt(draft, feedback),
            model=self.settings.model.student_model,
            temperature=0.0,
            max_tokens=64,
        )
        return " ".join(response.split())
