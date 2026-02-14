# Enables postponed evaluation of type hints
# This allows using class names in type hints before the class is fully defined
from __future__ import annotations

# Imports ABC (Abstract Base Class) and abstractmethod
# Used to define interfaces that must be implemented by subclasses
from abc import ABC, abstractmethod

# Imports NumPy, commonly used for numerical arrays and vectors
import numpy as np

# Imports Iterable type for type hinting objects that can be iterated over
from pyparsing import Iterable


# Defines an abstract base class for embedding providers
class EmbeddingProvider(ABC):

    # Declares an abstract method
    # Any subclass MUST implement this method
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        # Takes a string as input
        # Returns a NumPy array representing the text embedding
        ...


# Defines an abstract base class for chat / LLM providers
class ChatProvider(ABC):

    # Abstract method that must be implemented by subclasses
    @abstractmethod
    def chat(self, prompt: str) -> str:
        # Takes a prompt string
        # Returns a full response string from the model
        ...
# the ... means:

# “There is no implementation here.”

    # Optional streaming support method
    # Subclasses can override this for real streaming behavior
    def stream_chat(self, prompt: str) -> Iterable[str]:
        """
        Stream text chunks from the LLM.
        Providers can override this for true streaming.
        """

        # Default behavior: no real streaming
        # Calls the normal chat() method and yields the full result as one chunk
        yield self.chat(prompt)
