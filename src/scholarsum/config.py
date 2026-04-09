from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final


KEYWORD_QUERY_PRESETS: Final[dict[str, str]] = {
    "query1": "study design methodology key findings implications limitations",
    "query2": "background objectives methods results conclusions future work",
    "query3": "research question experimental approach main outcomes relevance",
}

_DOTENV_LOADED = False


def _parse_dotenv_value(raw_value: str) -> str:
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _load_dotenv() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return

    cwd = Path.cwd().resolve()
    candidates = [cwd / ".env", *[parent / ".env" for parent in cwd.parents]]
    for candidate in candidates:
        if not candidate.exists():
            continue

        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                os.environ.setdefault(key, _parse_dotenv_value(value))
        break

    _DOTENV_LOADED = True


def _first_env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


@dataclass(slots=True)
class ModelSettings:
    api_key: str
    base_url: str | None = None
    student_model: str = "gpt-4o-mini"
    teacher_model: str = "gpt-4o-mini"
    graph_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.8
    max_tokens: int = 2048
    embedding_dim: int = 1536
    embedding_max_tokens: int = 8192
    tiktoken_model_name: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> "ModelSettings":
        _load_dotenv()
        api_key = _first_env("SCHOLARSUM_API_KEY", "GRAPHRAG_API_KEY", "OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "Missing API key. Set SCHOLARSUM_API_KEY, GRAPHRAG_API_KEY, or OPENAI_API_KEY."
            )

        student_model = _first_env("SCHOLARSUM_STUDENT_MODEL", "GRAPHRAG_MODEL", "OPENAI_MODEL", default="gpt-4o-mini")
        teacher_model = _first_env("SCHOLARSUM_TEACHER_MODEL", default=student_model)
        graph_model = _first_env("SCHOLARSUM_GRAPH_MODEL", "GRAPHRAG_MODEL", default=student_model)

        return cls(
            api_key=api_key,
            base_url=_first_env("SCHOLARSUM_BASE_URL", "GRAPHRAG_BASE_URL", "OPENAI_BASE_URL"),
            student_model=student_model or "gpt-4o-mini",
            teacher_model=teacher_model or student_model or "gpt-4o-mini",
            graph_model=graph_model or student_model or "gpt-4o-mini",
            embedding_model=_first_env(
                "SCHOLARSUM_EMBEDDING_MODEL",
                "GRAPHRAG_EMBEDDING_MODEL",
                "OPENAI_EMBEDDING_MODEL",
                default="text-embedding-3-small",
            )
            or "text-embedding-3-small",
            temperature=float(_first_env("SCHOLARSUM_TEMPERATURE", default="0.8") or "0.8"),
            max_tokens=int(_first_env("SCHOLARSUM_MAX_TOKENS", default="2048") or "2048"),
            embedding_dim=int(_first_env("SCHOLARSUM_EMBEDDING_DIM", default="1536") or "1536"),
            embedding_max_tokens=int(
                _first_env("SCHOLARSUM_EMBEDDING_MAX_TOKENS", default="8192") or "8192"
            ),
            tiktoken_model_name=_first_env(
                "SCHOLARSUM_TIKTOKEN_MODEL",
                default=student_model or "gpt-4o-mini",
            )
            or "gpt-4o-mini",
        )


@dataclass(slots=True)
class ScholarSumSettings:
    model: ModelSettings
    working_dir: Path = field(default_factory=lambda: Path("workdir"))
    max_iterations: int = 5
    major_revision_threshold: float = 0.60
    minor_revision_threshold: float = 0.85
    moderate_revision_rounds: int = 2
    reference_top_k: int = 5
    reference_sample_ratio: float = 1.0
    reference_sample_seed: int = 42
    keyword_strategy: str = "query3"
    response_type: str = "single-paragraph scientific abstract in 180-220 words"
    entity_top_k: int = 20
    community_level: int = 2
    reference_index_batch_size: int = 64
    enable_llm_cache: bool = True

    def __post_init__(self) -> None:
        self.working_dir = Path(self.working_dir)
        if self.keyword_strategy not in KEYWORD_QUERY_PRESETS and self.keyword_strategy != "adaptive":
            raise ValueError(
                f"Unsupported keyword strategy: {self.keyword_strategy}. "
                f"Use one of {sorted(KEYWORD_QUERY_PRESETS)} or 'adaptive'."
            )
        if self.major_revision_threshold > self.minor_revision_threshold:
            raise ValueError("major_revision_threshold must be <= minor_revision_threshold.")
        if not 0.0 < self.reference_sample_ratio <= 1.0:
            raise ValueError("reference_sample_ratio must be in the interval (0, 1].")
        if self.reference_index_batch_size <= 0:
            raise ValueError("reference_index_batch_size must be a positive integer.")

    @classmethod
    def from_env(cls, working_dir: str | Path | None = None) -> "ScholarSumSettings":
        _load_dotenv()
        return cls(
            model=ModelSettings.from_env(),
            working_dir=Path(working_dir or _first_env("SCHOLARSUM_WORKDIR", default="workdir") or "workdir"),
            max_iterations=int(_first_env("SCHOLARSUM_MAX_ITERATIONS", default="5") or "5"),
            major_revision_threshold=float(
                _first_env("SCHOLARSUM_MAJOR_THRESHOLD", default="0.60") or "0.60"
            ),
            minor_revision_threshold=float(
                _first_env("SCHOLARSUM_MINOR_THRESHOLD", default="0.85") or "0.85"
            ),
            moderate_revision_rounds=int(
                _first_env("SCHOLARSUM_MODERATE_ROUNDS", default="2") or "2"
            ),
            reference_top_k=int(_first_env("SCHOLARSUM_REFERENCE_TOP_K", default="5") or "5"),
            reference_sample_ratio=float(
                _first_env("SCHOLARSUM_REFERENCE_SAMPLE_RATIO", default="1.0") or "1.0"
            ),
            reference_sample_seed=int(
                _first_env("SCHOLARSUM_REFERENCE_SAMPLE_SEED", default="42") or "42"
            ),
            keyword_strategy=_first_env("SCHOLARSUM_KEYWORD_STRATEGY", default="query3") or "query3",
            response_type=_first_env(
                "SCHOLARSUM_RESPONSE_TYPE",
                default="single-paragraph scientific abstract in 180-220 words",
            )
            or "single-paragraph scientific abstract in 180-220 words",
            entity_top_k=int(_first_env("SCHOLARSUM_ENTITY_TOP_K", default="20") or "20"),
            community_level=int(_first_env("SCHOLARSUM_COMMUNITY_LEVEL", default="2") or "2"),
            reference_index_batch_size=int(
                _first_env("SCHOLARSUM_REFERENCE_INDEX_BATCH_SIZE", default="64") or "64"
            ),
            enable_llm_cache=(_first_env("SCHOLARSUM_ENABLE_LLM_CACHE", default="true") or "true").lower()
            in {"1", "true", "yes"},
        )
