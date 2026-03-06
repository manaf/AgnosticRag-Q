from __future__ import annotations
import os
import numpy as np
from google import genai
from pyparsing import Iterable
from .base import EmbeddingProvider, ChatProvider

def _key(api_key: str | None) -> str:
    return api_key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")

class GeminiEmbedding(EmbeddingProvider):
    def __init__(self, model: str, api_key: str | None = None):
        k = _key(api_key)
        self._client = genai.Client(api_key=k) if k else None
        self.model = model

    def _require_client(self):
        if not self._client:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is missing.")
        return self._client

    def embed(self, text: str) -> np.ndarray:
        r = self._require_client().models.embed_content(model=self.model, contents=text or "")
        if hasattr(r, "embeddings") and r.embeddings:
            vec = r.embeddings[0].values
        else:
            vec = r.embedding.values
        return np.array(vec, dtype=np.float32)

class GeminiChat(ChatProvider):
    def __init__(self, model: str, api_key: str | None = None):
        k = _key(api_key)
        self._client = genai.Client(api_key=k) if k else None
        self.model = model

    def _require_client(self):
        if not self._client:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is missing.")
        return self._client

    def chat(self, prompt: str) -> str:
        r = self._require_client().models.generate_content(model=self.model, contents=prompt)
        return getattr(r, "text", "") or ""

    # Best-effort streaming (SDK dependent)
    def stream_chat(self, prompt: str) -> Iterable[str]:
        client = self._require_client()
        stream_fn = getattr(client.models, "generate_content_stream", None)
        if callable(stream_fn):
            for part in stream_fn(model=self.model, contents=prompt):
                txt = getattr(part, "text", "")
                if txt:
                    yield txt
        else:
            yield self.chat(prompt)