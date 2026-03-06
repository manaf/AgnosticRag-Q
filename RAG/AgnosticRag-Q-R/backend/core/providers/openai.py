from __future__ import annotations
import os
from typing import Iterable
import numpy as np
from openai import OpenAI
from .base import EmbeddingProvider, ChatProvider

class OpenAIEmbedding(EmbeddingProvider):
    def __init__(self, model: str, api_key: str | None = None):
        self._key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._client: OpenAI | None = OpenAI(api_key=self._key) if self._key else None
        self.model = model

    def _require_client(self) -> OpenAI:
        if not self._client:
            raise ValueError("OPENAI_API_KEY is missing.")
        return self._client

    def embed(self, text: str) -> np.ndarray:
        r = self._require_client().embeddings.create(model=self.model, input=text or "")
        return np.array(r.data[0].embedding, dtype=np.float32)

class OpenAIChat(ChatProvider):
    def __init__(self, model: str, api_key: str | None = None):
        self._key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._client: OpenAI | None = OpenAI(api_key=self._key) if self._key else None
        self.model = model

    def _require_client(self) -> OpenAI:
        if not self._client:
            raise ValueError("OPENAI_API_KEY is missing.")
        return self._client
    def chat(self, prompt: str) -> str:
        client = self._require_client()
        r = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return r.choices[0].message.content or ""

    def stream_chat(self, prompt: str) -> Iterable[str]:
        client = self._require_client()
        stream = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta