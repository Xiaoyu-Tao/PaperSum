from __future__ import annotations

from .config import ScholarSumSettings
from .kg_engine import LightweightKGEngine
from .llm import OpenAICompatClient


class KGReasoningAdapter:
    def __init__(self, settings: ScholarSumSettings, llm_client: OpenAICompatClient) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self._engine = LightweightKGEngine(settings, llm_client)

    def index_document(self, document: str) -> None:
        self._engine.index_document(document)

    def query(
        self,
        prompt: str,
        *,
        mode: str,
        retrieval_query: str | None = None,
        paper_title: str = "",
    ) -> str:
        return self._engine.query(
            prompt,
            mode=mode,
            retrieval_query=retrieval_query,
            paper_title=paper_title,
        )
