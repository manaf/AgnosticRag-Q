from __future__ import annotations
from typing import Iterable
import numpy as np
import ollama
from .base import EmbeddingProvider, ChatProvider

class OllamaEmbedding(EmbeddingProvider):
    def __init__(self, model: str):
        self.model = model
    def embed(self, text: str) -> np.ndarray:
        resp = ollama.embeddings(model=self.model, prompt=text or "")
        return np.array(resp["embedding"], dtype=np.float32)

class OllamaChat(ChatProvider):
    def __init__(self, model: str):
        self.model = model
    def chat(self, prompt: str) -> str:
        resp = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return resp["message"]["content"]

    # Native streaming support via Ollama
    def stream_chat(self, prompt: str) -> Iterable[str]:
        stream = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for part in stream:
            msg = part.get("message") or {}
            chunk = msg.get("content") or ""
            if chunk:
                yield chunk