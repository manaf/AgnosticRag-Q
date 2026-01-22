from __future__ import annotations
from typing import Any, Dict

from default_config import GEMINI_PROVIDER, OLLAMA_PROVIDER, OPENAI_PROVIDER

# from core.settings_store import OLLAMA, OPENAI, GEMINI
from .base import EmbeddingProvider, ChatProvider
from .ollama import OllamaEmbedding, OllamaChat
from .openai import OpenAIEmbedding, OpenAIChat
from .gemini import GeminiEmbedding, GeminiChat

def make_embedding_provider(s: Dict[str, Any]) -> EmbeddingProvider:
    p = (s.get("embedding_provider") or OLLAMA_PROVIDER).strip().lower()
    model = s["embedding_model"]
    if p == OLLAMA_PROVIDER:
        return OllamaEmbedding(model=model)
    if p == OPENAI_PROVIDER:
        return OpenAIEmbedding(model=model, api_key=(s.get("openai_api_key") or None))
    if p == GEMINI_PROVIDER:
        return GeminiEmbedding(model=model, api_key=(s.get("gemini_api_key") or None))
    raise ValueError(f"Invalid embedding_provider: {p}")

def make_chat_provider(s: Dict[str, Any]) -> ChatProvider:
    p = (s.get("main_provider") or OLLAMA_PROVIDER).strip().lower()
    model = s["main_model"]
    if p == OLLAMA_PROVIDER:
        return OllamaChat(model=model)
    if p == OPENAI_PROVIDER:
        return OpenAIChat(model=model, api_key=(s.get("openai_api_key") or None))
    if p == GEMINI_PROVIDER:
        return GeminiChat(model=model, api_key=(s.get("gemini_api_key") or None))
    raise ValueError(f"Invalid main_provider: {p}")

# def make_translate_chat_provider(s: Dict[str, Any]) -> ChatProvider:
#     p = (s.get("translate_provider") or OLLAMA).strip().lower()
#     model = s["translate_model"]
#     if p == OLLAMA:
#         return OllamaChat(model=model)
#     if p == OPENAI:
#         return OpenAIChat(model=model, api_key=(s.get("openai_api_key") or None))
#     if p == GEMINI:
#         return GeminiChat(model=model, api_key=(s.get("gemini_api_key") or None))
#     raise ValueError(f"Invalid translate_provider: {p}")

def make_translate_chat_provider(s: Dict[str, Any]) -> ChatProvider:
    s2 = dict(s)
    s2["main_provider"] = s.get("translate_provider") or s.get("main_provider")
    s2["main_model"] = s.get("translate_model") or s.get("main_model")
    return make_chat_provider(s2)

def make_rewrite_chat_provider(s: Dict[str, Any]) -> ChatProvider:
    s2 = dict(s)
    s2["main_provider"] = s.get("rewrite_provider") or s.get("main_provider")
    s2["main_model"] = s.get("rewrite_model") or s.get("main_model")
    return make_chat_provider(s2)
    
def make_rewrite_chat_provider1(provider_name: str, model: str, **kwargs):
    """
    Provider factory for rewrite LLM
    """
    return make_chat_provider(provider_name=provider_name, model=model, **kwargs)