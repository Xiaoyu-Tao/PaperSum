from __future__ import annotations

from typing import Any

import numpy as np
from openai import APIConnectionError, AsyncOpenAI, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import ModelSettings


def _build_messages(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    return messages


class OpenAICompatClient:
    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        client_kwargs: dict[str, Any] = {"api_key": settings.api_key}
        if settings.base_url:
            client_kwargs["base_url"] = settings.base_url
        self._sync_client = OpenAI(**client_kwargs)
        self._async_client = AsyncOpenAI(**client_kwargs)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    )
    def complete(
        self,
        prompt: str,
        *,
        model: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        response = self._sync_client.chat.completions.create(
            model=model,
            messages=_build_messages(prompt, system_prompt, history_messages),
            temperature=self.settings.temperature if temperature is None else temperature,
            max_tokens=self.settings.max_tokens if max_tokens is None else max_tokens,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    )
    async def acomplete(
        self,
        prompt: str,
        *,
        model: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        response = await self._async_client.chat.completions.create(
            model=model,
            messages=_build_messages(prompt, system_prompt, history_messages),
            temperature=self.settings.temperature if temperature is None else temperature,
            max_tokens=self.settings.max_tokens if max_tokens is None else max_tokens,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    )
    def embed(self, texts: list[str], *, model: str | None = None) -> np.ndarray:
        response = self._sync_client.embeddings.create(
            model=model or self.settings.embedding_model,
            input=texts,
            encoding_format="float",
        )
        return np.array([item.embedding for item in response.data], dtype=float)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    )
    async def aembed(self, texts: list[str], *, model: str | None = None) -> np.ndarray:
        response = await self._async_client.embeddings.create(
            model=model or self.settings.embedding_model,
            input=texts,
            encoding_format="float",
        )
        return np.array([item.embedding for item in response.data], dtype=float)
