from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Optional dependency: python-dotenv
try:
    from dotenv import load_dotenv as _load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    _load_dotenv = None

# Models config (provided by your project)
sys.path.insert(0, str(Path(__file__).parent))
from default_config import DEFAULT_ANSWER_PROMPT_TEMPLATE, DEFAULT_APP_ID, DEFAULT_COLLECTION_PREFIX, DEFAULT_DOCS_DIR, DEFAULT_ENABLE_RERANK, DEFAULT_ENV_PATH, DEFAULT_HISTORY_MAX_TURNS, DEFAULT_HISTORY_TTL_SECONDS, DEFAULT_HISTORY_TURNS, DEFAULT_PROVIDER, DEFAULT_QDRANT_URL, DEFAULT_REDIS_URL, DEFAULT_RERANK_PROMPT_TEMPLATE, DEFAULT_SESSION_ID, DEFAULT_TEXT_GROUP_LINES, DEFAULT_TOPK_RETRIEVE, DEFAULT_TOPK_USE, DEFAULT_TRANSLATE_PROMPT_TEMPLATE, DEFAULT_USER_ID, GEMINI_PROVIDER, OLLAMA_PROVIDER, OPENAI_PROVIDER, default_settings
from models_config import (  # type: ignore
    CHAT_MODELS,
    CHAT_MODELS_GEMINI,
    CHAT_MODELS_OPENAI,
    DEFAULT_MODEL,
    EMBEDDING_MODEL,
    EMBEDDING_MODELS,
    EMBEDDING_MODELS_GEMINI,
    EMBEDDING_MODELS_OPENAI,
)

# ------------------ App Defaults ------------------

APP_TITLE = "AgnosticRag-Q : RAG GUI (CSV/TXT) : Qdrant Local + Ollama (Embeddings + Chat)"

def safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def safe_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes", "y", "on"):
            return True
        if v in ("false", "0", "no", "n", "off"):
            return False
    return default


def detect_provider_for_model(model_name: str, *, kind: str) -> str:
    name = (model_name or "").strip()
    if not name:
        return OLLAMA_PROVIDER

    if kind == "embedding":
        if name in EMBEDDING_MODELS_GEMINI:
            return GEMINI_PROVIDER
        if name in EMBEDDING_MODELS_OPENAI:
            return OPENAI_PROVIDER
        return OLLAMA_PROVIDER

    if kind == "chat":
        if name in CHAT_MODELS_GEMINI:
            return GEMINI_PROVIDER
        if name in CHAT_MODELS_OPENAI:
            return OPENAI_PROVIDER
        return OLLAMA_PROVIDER

    raise ValueError("kind must be 'embedding' or 'chat'")


def resolve_docs_dir(script_dir: Path, raw_value: str) -> Path:
    p = (raw_value or "").strip()
    if not p:
        return Path(DEFAULT_DOCS_DIR)

    path = Path(p)
    if path.is_absolute():
        return path
    return (script_dir / path).resolve()


def load_env(env_path_value: str, *, script_dir: Path) -> Optional[Path]:
    raw = (env_path_value or "").strip()
    if not raw:
        return None

    env_path = Path(raw)
    if not env_path.is_absolute():
        env_path = (script_dir / env_path).resolve()

    if not env_path.exists():
        return env_path

    if _load_dotenv is not None:
        _load_dotenv(env_path)
        return env_path

    # Minimal .env parser (fallback if python-dotenv isn't installed)
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)

    return env_path



def load_settings(path: Path) -> Dict[str, Any]:
    defaults = default_settings()
    if not path.exists():
        try:
            path.write_text(json.dumps(defaults, indent=2), encoding="utf-8")
        except Exception:
            pass
        return defaults

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
    except Exception:
        try:
            path.write_text(json.dumps(defaults, indent=2), encoding="utf-8")
        except Exception:
            pass
        return defaults

    merged = dict(defaults)
    merged.update(data)
    return merged


def save_settings(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
