from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from pyparsing import Iterable

class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, text: str) -> np.ndarray: ...

class ChatProvider(ABC):
    @abstractmethod
    def chat(self, prompt: str) -> str: ...

    # Streaming support (default fallback: non-streaming)
    def stream_chat(self, prompt: str) -> Iterable[str]:
        """
        Stream text chunks from the LLM.
        Providers can override this for true streaming.
        """
        yield self.chat(prompt)