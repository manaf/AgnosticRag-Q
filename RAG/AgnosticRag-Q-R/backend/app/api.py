from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Optional

import mimetypes
from fastapi import APIRouter, HTTPException, Body, Request, Query, File, UploadFile, Form
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field

from app.project_root import PROJECT_ROOT_API
from app.app_state import _get_engine, _get_state_settings, _rebuild_engine, get_redis, rebuild_and_bind_redis_store
from backend.core.engine_qdrant import AnswerQueryParams, RAGEngineQdrant, build_index_from_folder_Params
from backend.core.redis_store import RedisStore
from core.settings_store import load_settings, save_settings, reset_settings
from core.engine_factory import make_engine
from core.jobs import create_job, get_job as _get_job, list_jobs as _list_jobs
from core.prompt_history import format_history_for_prompt

# Optional model lists (if you keep models_config.py)
from models_config import (
    CHAT_MODELS_OLLAMA, CHAT_MODELS_OPENAI, CHAT_MODELS_GEMINI, EMBEDDING_MODELS_COLPALI, EMBEDDING_MODELS_COLQWEN,
    EMBEDDING_MODELS_OLLAMA, EMBEDDING_MODELS_OPENAI, EMBEDDING_MODELS_GEMINI,
    EMBEDDING_MODELS_COLPALI, EMBEDDING_MODELS_COLQWEN,
)
from default_config import REDIS_REBUILD_KEYS

router = APIRouter()


def _safe_int(x, default: int) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _safe_bool(x, default: bool) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        v = x.strip().lower()
        if v in ("true", "1", "yes", "y", "on"):
            return True
        if v in ("false", "0", "no", "n", "off"):
            return False
    return default


class SettingsIn(BaseModel):
    qdrant_url: Optional[str] = None
    # qdrant_api_key: Optional[str] = None
    collection_prefix: Optional[str] = None
    topk_retrieve: Optional[int] = None
    topk_use: Optional[int] = None
    enable_rerank: Optional[bool] = None
    text_group_lines: Optional[int] = None
    embedding_model: Optional[str] = None
    main_model: Optional[str] = None
    translate_model: Optional[str] = None
    rewrite_model: Optional[str] = None
    enable_structured_csv_lookup: Optional[bool] = None
    enable_exact_filter_first:Optional[bool] = None
    enable_qdrant_hybrid_search_csv:Optional[bool] = None
    enable_muvera_for_multi_vector_image: Optional[bool] = None
    use_muvera_for_multi_vector_image: Optional[bool] = None
    docs_dir: Optional[str] = None
    txt_chunk_chars: Optional[int] = None
    txt_overlap: Optional[int] = None
    batch_size: Optional[int] = None
    rerank_prompt_template: Optional[str] = None
    answer_prompt_template: Optional[str] = None
    answer_prompt_template_text: Optional[str] = None
    answer_prompt_template_image: Optional[str] = None
    translate_prompt_template: Optional[str] = None
    rewrite_prompt_template: Optional[str] = None
    enable_auto_translate: Optional[bool] = None
    enable_rewrite: Optional[bool] = None
    main_provider: Optional[str] = None
    embedding_provider: Optional[str] = None
    translate_provider: Optional[str] = None
    rewrite_provider: Optional[str] = None
    env_path: Optional[str] = None
    redis_url: Optional[str] = None
    redis_store: Optional[str] = None
    redis_prefix: Optional[str] = None    
    app_id: Optional[str] = None
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    history_turns: Optional[int] = None
    history_rewrite_turns: Optional[int] = None
    history_max_turns: Optional[int] = None
    history_ttl_seconds: Optional[int] = None
    is_paragraph_enable: Optional[bool] = None
    paragraph_end_str: Optional[str] = None
    include_marker: Optional[bool] = None
    marker_contains: Optional[bool] = None


class QueryIn(BaseModel):
    query: str = Field(..., description="User question")

    # Conversation identifiers (optional per-request overrides)
    app_id: Optional[str] = Field(None, description="Application ID")
    session_id: Optional[str] = Field(None, description="Session ID")
    user_id: Optional[str] = Field(None, description="User ID")

    # History controls (optional per-request overrides)
    history_turns: Optional[int] = Field(None, ge=0, le=50, description="How many recent turns to include in the prompt")
    history_rewrite_turns: Optional[int] = Field(None, ge=0, le=50, description="How many recent turns to include ONLY for rewrite_query (must be <= history_turns)",    )
    history_max_turns: Optional[int] = Field(None, ge=0, le=50000, description="Max turns to keep in Redis per session")
    history_ttl_seconds: Optional[int] = Field(None, ge=0, le=31536000, description="History TTL in seconds")

    # Retrieval controls (optional overrides)
    topk_retrieve: Optional[int] = None
    topk_use: Optional[int] = None
    enable_rerank: Optional[bool] = None

    is_paragraph_enable: Optional[bool] = None
    paragraph_end_str: Optional[str] = None
    include_marker: Optional[bool] = None
    marker_contains: Optional[bool] = None    
    enable_structured_csv_lookup: Optional[bool] = None
    enable_exact_filter_first: Optional[bool] = None
    enable_qdrant_hybrid_search_csv: Optional[bool] = None
    enable_muvera_for_multi_vector_image: Optional[bool] = None
    use_muvera_for_multi_vector_image: Optional[bool] = None
    collection_prefix: Optional[str] = None
    answer_prompt_template: Optional[str] = None
    enable_rewrite: Optional[bool] = None

class BuildIndexIn(BaseModel):
    docs_dir: Optional[str] = None
    batch_size: Optional[int] = None
    txt_chunk_chars: Optional[int] = None
    txt_overlap: Optional[int] = None
    group_lines: Optional[int] = None
    is_paragraph_enable: Optional[bool] = None
    paragraph_end_str: Optional[str] = None
    include_marker: Optional[bool] = None
    marker_contains: Optional[bool] = None
    enable_structured_csv_lookup: Optional[bool] = None
    enable_exact_filter_first: Optional[bool] = None
    enable_qdrant_hybrid_search_csv: Optional[bool] = None
    enable_muvera_for_multi_vector_image: Optional[bool] = None
    # use_muvera_for_multi_vector_image: Optional[bool] = None
    collection_prefix: Optional[str] = None

@router.get("/health")
def health():
    return {"status": "healthy"}

@router.get("/files/image")
def serve_image(filename: str = Query(...), request: Request = None):
    s = _get_state_settings(request)
    docs_dir = (s.get("docs_dir") or "").strip()
    if not docs_dir:
        raise HTTPException(status_code=400, detail="docs_dir not configured in settings.")

    # Strip any path separators from filename to prevent directory traversal
    safe_name = Path(filename).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    docs_path = Path(docs_dir)
    if not docs_path.is_absolute():
        # docs_dir is relative to project root (parent of backend/), not backend/ itself
        docs_path = (PROJECT_ROOT_API.parent / docs_path).resolve()

    file_path = (docs_path / safe_name).resolve()

    # Security: ensure resolved path stays inside docs_dir
    try:
        file_path.relative_to(docs_path)
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied.")

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {safe_name}")

    mime_type, _ = mimetypes.guess_type(str(file_path))
    return FileResponse(str(file_path), media_type=mime_type or "application/octet-stream")

_ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".gif"}

@router.get("/files/image")
def serve_image(filename: str = Query(...), request: Request = None):
    candidate = Path(filename)

    # If the stored value is an absolute path (new image collections store full path),
    # serve it directly — independent of current docs_dir setting.
    if candidate.is_absolute():
        file_path = candidate.resolve()
        if file_path.suffix.lower() not in _ALLOWED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail="Not an allowed image type.")
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"Image not found: {file_path.name}")
        mime_type, _ = mimetypes.guess_type(str(file_path))
        return FileResponse(str(file_path), media_type=mime_type or "application/octet-stream")

    # Fallback: resolve relative filename against docs_dir (text search source files).
    s = _get_state_settings(request)
    docs_dir = (s.get("docs_dir") or "").strip()
    if not docs_dir:
        raise HTTPException(status_code=400, detail="docs_dir not configured in settings.")

    safe_name = candidate.name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    docs_path = Path(docs_dir)
    if not docs_path.is_absolute():
        docs_path = (PROJECT_ROOT_API.parent / docs_path).resolve()

    file_path = (docs_path / safe_name).resolve()

    try:
        file_path.relative_to(docs_path)
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied.")

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {safe_name}")

    mime_type, _ = mimetypes.guess_type(str(file_path))
    return FileResponse(str(file_path), media_type=mime_type or "application/octet-stream")


@router.get("/settings", summary="Get settings", operation_id="Get settings")
def get_settings():
    return load_settings(PROJECT_ROOT_API)


@router.post("/settings")
async def update_settings(body: SettingsIn, request: Request):
    redis_store = get_redis(request)
    current = load_settings(PROJECT_ROOT_API)
    upd = {k: v for k, v in body.model_dump().items() if v is not None}
    merged = save_settings(PROJECT_ROOT_API, {**current, **upd})
    request.app.state.settings = merged
    try:
        _rebuild_engine(request, merged)
    except Exception as _eng_err:
        await redis_store.add_log(f"[WARN] Engine rebuild skipped: {_eng_err}")
    if any(k in upd for k in REDIS_REBUILD_KEYS):
        await rebuild_and_bind_redis_store(request.app, merged)
    await redis_store.add_log("Settings saved.")
    return merged


@router.post("/settings/reset")
async def reset(request: Request):
    redis_store = get_redis(request)
    s = reset_settings(PROJECT_ROOT_API)
    request.app.state.settings = s
    _rebuild_engine(request, s)    
    await rebuild_and_bind_redis_store(request.app, s)
    await redis_store.add_log("Settings reset to defaults.")
    return s


@router.get("/jobs")
def jobs(limit: int = 200, offset: int = 0):
    return _list_jobs(limit=limit, offset=offset)


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    st = _get_job(job_id)
    if not st:
        raise HTTPException(status_code=404, detail="Job not found")
    return st


@router.get("/qdrant/collections")
def list_collections():
    s = load_settings(PROJECT_ROOT_API)
    try:
        eng = make_engine(PROJECT_ROOT_API, s)
        cols = eng.client.get_collections()
        return {"collections": [c.name for c in cols.collections]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _detect_provider_from_model(model: str) -> str:
    """Detect embedding provider from a model name using the known model lists."""
    if not model:
        return ''
    if model in EMBEDDING_MODELS_COLPALI or 'colpali' in model.lower():
        return 'colpali'
    if model in EMBEDDING_MODELS_COLQWEN or 'colqwen' in model.lower():
        return 'colqwen'
    if model in EMBEDDING_MODELS_OPENAI:
        return 'openai'
    if model in EMBEDDING_MODELS_OLLAMA:
        return 'ollama'
    if model in EMBEDDING_MODELS_GEMINI:
        return 'gemini'
    return ''


@router.get("/qdrant/collections/info")
def get_collections_info(request: Request):
    """List all Qdrant collections with parsed type, provider and model info."""
    def _parse(name: str) -> dict:
        # Image: prefix__slug__multivector_image__dim{N}__{muvera|nomuvera}
        m = re.match(r'^(.+)__(.+)__multivector_image__dim(\d+)__(muvera|nomuvera)$', name)
        if m:
            prefix, slug, dim, muvera = m.groups()
            return {'name': name, 'prefix': prefix, 'model_slug': slug, 'type': 'image',
                    'provider': '', 'muvera': muvera == 'muvera', 'dim': int(dim)}
        # Text: prefix__slug__dim{N}__{dense|hybrid}
        m = re.match(r'^(.+)__(.+)__dim(\d+)__(dense|hybrid)$', name)
        if m:
            prefix, slug, dim, mode = m.groups()
            return {'name': name, 'prefix': prefix, 'model_slug': slug, 'type': 'text',
                    'provider': '', 'dim': int(dim), 'mode': mode}
        return {'name': name, 'prefix': name, 'model_slug': '', 'type': 'unknown', 'provider': ''}

    try:
        eng = _get_engine(request)
        cols = eng.client.get_collections().collections
        result = []
        for c in cols:
            info = _parse(c.name)
            # Read exact model name from a sample point payload
            try:
                pts, _ = eng.client.scroll(collection_name=c.name, limit=1, with_payload=True)
                embedding_model = (pts[0].payload or {}).get('embedding_model', info.get('model_slug', '')) if pts else info.get('model_slug', '')
            except Exception:
                embedding_model = info.get('model_slug', '')
            info['embedding_model'] = embedding_model
            # Detect provider from the actual model name (works for all provider types)
            info['provider'] = _detect_provider_from_model(embedding_model)
            # Point count
            try:
                ci = eng.client.get_collection(c.name)
                info['points_count'] = int(getattr(ci, 'points_count', 0) or 0)
            except Exception:
                info['points_count'] = 0
            result.append(info)
        return {'collections': result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/qdrant/collections/latest")
def latest_collection():
    s = load_settings(PROJECT_ROOT_API)
    try:
        eng = make_engine(PROJECT_ROOT_API, s)
        cols = eng.client.get_collections()
        names = [c.name for c in cols.collections]
        pref = s.get("collection_prefix", "")
        pref_hits = [n for n in names if n.startswith(pref)]
        return {"latest": (pref_hits[-1] if pref_hits else (names[-1] if names else ""))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/ping/qdrantWithInfo")
async def ping_qdrantWithInfo(request: Request):

    try:
        redis_store = None
        # Redis is OPTIONAL — never break ping if it's down
        try:
            redis_store = get_redis(request)
        except Exception:
            redis_store = None        
        eng = _get_engine(request)
        cols = eng.client.get_collections()
        collections_count = len(cols.collections)

        # preview current collection name (even if not built yet)
        current_collection = eng.get_or_preview_collection_name()

        points_count = 0
        try:
            if eng.client.collection_exists(collection_name=current_collection):
                info = eng.client.get_collection(collection_name=current_collection)
                # Qdrant returns points count in different fields depending on version
                points_count = int(getattr(info, "points_count", 0) or 0)
        except Exception:
            points_count = 0

        msg = (
            f"[Qdrant] Connected OK\n"
            f"Collections: {collections_count}\n"
            f"Current Collection: {current_collection}\n"
            f"Points (Vectors): {points_count}\n"
            f"hybrid_enabled_in_engine: {eng.enable_qdrant_hybrid_search_csv}\n"
            f"is_multivector_image_provider: {eng.is_multivector_image_provider}\n"
            f"enable_muvera_for_multi_vector_image: {eng.enable_muvera_for_multi_vector_image}\n"
            f"collection_is_hybrid: {eng._collection_is_hybrid(current_collection) if current_collection else None}\n"
            f"mismatch: {eng.enable_qdrant_hybrid_search_csv != eng._collection_is_hybrid(current_collection) if current_collection else None}\n"            
        )
        if redis_store:
            await redis_store.add_log("Qdrant ping OK", "INFO")        
        return {"ok": True, "collections_info" : msg}
    except Exception as e:
        if redis_store:
            await redis_store.add_log(f"Qdrant ping failed: {e}", "ERROR")
        raise HTTPException(status_code=503, detail=f"Qdrant not reachable: {e}")
    
@router.get("/ping/qdrant")
async def ping_qdrant(request: Request):
    s = load_settings(PROJECT_ROOT_API)
    redis_store = get_redis(request)

    try:
        eng = make_engine(PROJECT_ROOT_API, s)
        cols = eng.client.get_collections()
        await redis_store.add_log(f"Qdrant OK. collections={len(cols.collections)}")
        return {"ok": True, "collections_count": len(cols.collections)} #
    except Exception as e:
        await redis_store.add_log(f"Qdrant ping failed: {e}", "ERROR")
        raise HTTPException(status_code=503, detail=f"Qdrant not reachable: {e}")

def get_build_index_from_folder_params(s: Dict[str, Any], body: BuildIndexIn | None = Body(default=None)):
    body = body or BuildIndexIn()

    docs_dir = body.docs_dir or s.get("docs_dir")
    if not docs_dir:
        raise HTTPException(status_code=400, detail="docs_dir is required (in request or settings).")

    # Resolve relative paths from project root (same logic as serve_image endpoint)
    docs_path = Path(docs_dir)
    if not docs_path.is_absolute():
        docs_path = (PROJECT_ROOT_API.parent / docs_path).resolve()

    batch_size = body.batch_size or _safe_int(s.get("batch_size", 64), 64)
    txt_chunk_chars = body.txt_chunk_chars or _safe_int(s.get("txt_chunk_chars", 900), 900)
    txt_overlap = body.txt_overlap or _safe_int(s.get("txt_overlap", 120), 120)
    group_lines = body.group_lines or _safe_int(s.get("text_group_lines", 1), 1)

    is_paragraph_enable = (body.is_paragraph_enable if body.is_paragraph_enable is not None else bool(s.get('is_paragraph_enable', False)))
    paragraph_end_str   = (body.paragraph_end_str   if body.paragraph_end_str   is not None else str(s.get('paragraph_end_str', '') or ''))
    include_marker      = (body.include_marker      if body.include_marker      is not None else bool(s.get('include_marker', False)))
    marker_contains      = (body.marker_contains      if body.marker_contains      is not None else bool(s.get('marker_contains', False)))
    enable_structured_csv_lookup = (body.enable_structured_csv_lookup if body.enable_structured_csv_lookup is not None else bool(s.get('enable_structured_csv_lookup', False)))
    enable_qdrant_hybrid_search_csv = (body.enable_qdrant_hybrid_search_csv if body.enable_qdrant_hybrid_search_csv is not None else bool(s.get('enable_qdrant_hybrid_search_csv', False)))
    enable_muvera_for_multi_vector_image = (body.enable_muvera_for_multi_vector_image if body.enable_muvera_for_multi_vector_image is not None else bool(s.get('enable_muvera_for_multi_vector_image', False)))   
    collection_prefix   = (body.collection_prefix   if body.collection_prefix   is not None else str(s.get('collection_prefix', '') or ''))

    return build_index_from_folder_Params(
        docs_dir=docs_path, #Path(docs_dir),
        collection_prefix=collection_prefix,
        batch_size=batch_size,
        txt_chunk_chars=txt_chunk_chars,
        txt_overlap=txt_overlap,
        group_lines=group_lines,
        is_paragraph_enable=is_paragraph_enable,
        paragraph_end_str=paragraph_end_str,
        include_marker=include_marker,
        marker_contains=marker_contains,
        enable_structured_csv_lookup=enable_structured_csv_lookup,
        enable_qdrant_hybrid_search_csv=enable_qdrant_hybrid_search_csv,
        enable_muvera_for_multi_vector_image=enable_muvera_for_multi_vector_image,
    )

@router.post("/index/build")
async def build_index(request: Request, body: BuildIndexIn | None = Body(default=None)):
    redis_store = get_redis(request)
    s = load_settings(PROJECT_ROOT_API)
   
    try:
        eng = make_engine(PROJECT_ROOT_API, s)
        total = eng.build_index_from_folder(
            params=get_build_index_from_folder_params(body=body, s=s)
        )
        if redis_store is not None:
            await redis_store.add_log(f"Index build done. upserted={total} collection={eng.collection_name}")
        return {"upserted": total, "collection": eng.collection_name}
    except Exception as e:
        if redis_store is not None:
            await redis_store.add_log(f"Index build failed: {e}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/index/build_async")
def build_index_async(body: BuildIndexIn | None = Body(default=None)):
    s = load_settings(PROJECT_ROOT_API)

    def task():
        eng = make_engine(PROJECT_ROOT_API, s)
        total = eng.build_index_from_folder(
            params=get_build_index_from_folder_params(body=body, s=s)            
        )
        return {"upserted": total, "collection": eng.collection_name}

    return create_job("build_index", task ) #, log_fn=log)


# ---- shared helpers (place these above the endpoints in the same api.py) ----

async def _prepare_query_context(body: QueryIn, request: Request):
    """
    Shared preparation for /query and /query_stream.
    """
    s = _get_state_settings(request)

    topk_retrieve = body.topk_retrieve if body.topk_retrieve is not None else _safe_int(s.get("topk_retrieve", 10), 10)
    topk_use = body.topk_use if body.topk_use is not None else _safe_int(s.get("topk_use", 3), 3)
    enable_rerank = body.enable_rerank if body.enable_rerank is not None else _safe_bool(s.get("enable_rerank", False), False)

    is_paragraph_enable = body.is_paragraph_enable or _safe_bool(s.get("is_paragraph_enable", False), False)
    marker_contains = body.marker_contains or _safe_bool(s.get("marker_contains", False), False)
    include_marker = body.include_marker or _safe_bool(s.get("include_marker", False), False)
    paragraph_end_str = body.paragraph_end_str or s.get("paragraph_end_str")
    enable_structured_csv_lookup = body.enable_structured_csv_lookup or _safe_bool(s.get("enable_structured_csv_lookup", False), False)
    enable_exact_filter_first = body.enable_exact_filter_first or _safe_bool(s.get("enable_exact_filter_first", False), False)
    enable_qdrant_hybrid_search_csv = body.enable_qdrant_hybrid_search_csv or _safe_bool(s.get("enable_qdrant_hybrid_search_csv", False), False)
    enable_muvera_for_multi_vector_image = body.enable_muvera_for_multi_vector_image or _safe_bool(s.get("enable_muvera_for_multi_vector_image", False), False)
    use_muvera_for_multi_vector_image = body.use_muvera_for_multi_vector_image or _safe_bool(s.get("use_muvera_for_multi_vector_image", False), False)
    collection_prefix = body.collection_prefix or s.get("collection_prefix")
    # Use image prompt for image providers, text prompt otherwise
    _embedding_provider = s.get("embedding_provider", "")
    _is_image_provider = _embedding_provider in ("colpali", "colqwen")
    if _is_image_provider:
        answer_prompt_template = (
            body.answer_prompt_template
            or s.get("answer_prompt_template_image")
            or s.get("answer_prompt_template")
        )
    else:
        answer_prompt_template = (
            body.answer_prompt_template
            or s.get("answer_prompt_template")
        )
    enable_rewrite = body.enable_rewrite or _safe_bool(s.get("enable_rewrite", False), False)

    eng = _get_engine(request)
    redis_store = get_redis(request)

    app_id, session_id, user_id, history_turns, history_rewrite_turns, history_ttl, max_turns = _resolve_ids_and_history(
        body=body, settings=s
    )

    history_block = ""
    history_rewrite_block = ""
    history_used = 0
    history_rewrite_used = 0

    if eng.needs_history and redis_store is not None and history_turns > 0:
        turns = await redis_store.get_last_turns(
            app_id=app_id,
            user_id=user_id,
            session_id=session_id,
            n=history_turns,
        )
        history_block = format_history_for_prompt(turns)
        history_used = len(turns)

        if history_rewrite_turns > 0:
            rewrite_turns = turns[:history_rewrite_turns]
            history_rewrite_block = format_history_for_prompt(rewrite_turns)
            history_rewrite_used = len(rewrite_turns)

        await redis_store.add_log(f"[RAG] history_used={history_used}")
        await redis_store.add_log(f"[RAG] history_rewrite_used={history_rewrite_used}")

    original_query = body.query
    
    return {
        "s": s,
        "eng": eng,
        "redis_store": redis_store,
        "Ids": {"app_id": app_id, "user_id": user_id, "session_id": session_id},
        "original_query": original_query,
        "history_block": history_block,
        "history_rewrite_block": history_rewrite_block,
        "history_used": history_used,
        "history_rewrite_used": history_rewrite_used,
        "topk_retrieve": topk_retrieve,
        "topk_use": topk_use,
        "enable_rerank": enable_rerank,
        "is_paragraph_enable": is_paragraph_enable,
        "marker_contains": marker_contains,
        "include_marker": include_marker,
        "paragraph_end_str": paragraph_end_str,
        "enable_structured_csv_lookup": enable_structured_csv_lookup,
        "enable_exact_filter_first": enable_exact_filter_first,
        "enable_qdrant_hybrid_search_csv": enable_qdrant_hybrid_search_csv,
        "enable_muvera_for_multi_vector_image": enable_muvera_for_multi_vector_image,
        "use_muvera_for_multi_vector_image": use_muvera_for_multi_vector_image,
        "collection_prefix": collection_prefix,
        "answer_prompt_template": answer_prompt_template,
        "enable_rewrite": enable_rewrite,
    }

@dataclass
class BuildPayloadParams:
    s: dict
    eng: RAGEngineQdrant
    Ids: dict
    original_query: str
    final_query: str
    answerStr: str
    result: dict
    rewrite_query: str
    history_used: int
    history_rewrite_used: int
    history_block: str
    history_rewrite_block: str
    topk_retrieve: int
    topk_use: int
    enable_rerank: bool
    is_paragraph_enable: bool
    paragraph_end_str: str
    include_marker: bool
    marker_contains: bool
    enable_structured_csv_lookup: bool
    enable_exact_filter_first: bool
    enable_qdrant_hybrid_search_csv: bool
    enable_muvera_for_multi_vector_image: bool
    use_muvera_for_multi_vector_image: bool

def _build_payload(
    params: BuildPayloadParams
):
    queryStr = "".join([
        f"{params.final_query}",
        "" if params.final_query == params.original_query else f"\n(modified from original:\n{params.original_query})"
    ])

    return {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "query": queryStr,
        "answer": params.answerStr,
        "settings": {"topk_retrieve": params.topk_retrieve, "topk_use": params.topk_use, "enable_rerank": params.enable_rerank},
        "provider": {
            "main": params.s.get("main_provider"),
            "embedding": params.s.get("embedding_provider"),
            "translate": params.s.get("translate_provider"),
            "rewrite": params.s.get("rewrite_provider"),
        },
        "models": {
            "main": params.s.get("main_model"),
            "embedding": params.s.get("embedding_model"),
            "translate": params.s.get("translate_model"),
            "rewrite": params.s.get("rewrite_model"),
        },
        "Ids": params.Ids,
        "result": params.result,
        "enable_auto_translate": params.eng.enable_auto_translate,
        "enable_rewrite": params.eng.enable_rewrite,
        "rewrite_query": params.rewrite_query,
        "history_used": params.history_used,
        "history_rewrite_used": params.history_rewrite_used,
        "history_block": params.history_block,
        "history_rewrite_block": params.history_rewrite_block,
        "needs_history": params.eng.needs_history,
        "text_paragraph": {
            "is_enable": params.is_paragraph_enable,
            "paragraph_end_str": params.paragraph_end_str,
            "include_marker": params.include_marker,
            "marker_contains": params.marker_contains,
        },
        "enable_structured_csv_lookup": params.enable_structured_csv_lookup,
        "enable_exact_filter_first": params.enable_exact_filter_first,
        "enable_qdrant_hybrid_search_csv": params.enable_qdrant_hybrid_search_csv,
        "enable_muvera_for_multi_vector_image": params.enable_muvera_for_multi_vector_image,
        "use_muvera_for_multi_vector_image": params.use_muvera_for_multi_vector_image,
        "is_multivector_image_provider": params.eng.is_multivector_image_provider,
    }

def get_answer_query_params(ctx: dict[str, Any], body: QueryIn) -> AnswerQueryParams:
    return AnswerQueryParams(
        collection_prefix=ctx["collection_prefix"],
        history_block=ctx["history_block"],
        history_rewrite_block=ctx["history_rewrite_block"],
        query=body.query,
        top_k_retrieve=ctx["topk_retrieve"],
        top_k_use=ctx["topk_use"],
        enable_rerank=ctx["enable_rerank"],
        enable_exact_filter_first=ctx["enable_exact_filter_first"],
        answer_prompt_template=ctx["answer_prompt_template"],
        enable_rewrite=ctx["enable_rewrite"], 
    )

def get_build_payload_params(ctx: dict[str, Any], result: dict[str, Any], query_result: dict[str, Any]) -> BuildPayloadParams:
    return BuildPayloadParams(                                                                        
        s=ctx["s"],
        eng=ctx["eng"],
        Ids=ctx["Ids"],
        original_query=ctx["original_query"],
        final_query=result.get("query"), #body.query,
        answerStr=result.get("answer"), #answerStr,
        result=result,
        rewrite_query=query_result.get("rewrite_query"), #retrieval_query,
        history_used=ctx["history_used"],
        history_rewrite_used=ctx["history_rewrite_used"],
        history_block=ctx["history_block"],
        history_rewrite_block=ctx["history_rewrite_block"],
        topk_retrieve=ctx["topk_retrieve"],
        topk_use=ctx["topk_use"],
        enable_rerank=ctx["enable_rerank"],
        is_paragraph_enable=ctx["is_paragraph_enable"],
        paragraph_end_str=ctx["paragraph_end_str"],
        include_marker=ctx["include_marker"],
        marker_contains=ctx["marker_contains"],
        enable_structured_csv_lookup=ctx["enable_structured_csv_lookup"],
        enable_exact_filter_first=ctx["enable_exact_filter_first"],
        enable_qdrant_hybrid_search_csv=ctx["enable_qdrant_hybrid_search_csv"],
        enable_muvera_for_multi_vector_image=ctx["enable_muvera_for_multi_vector_image"],
        use_muvera_for_multi_vector_image=ctx["use_muvera_for_multi_vector_image"],
    )
# ---- endpoints (FULL) ----

@router.post("/query")
async def run_query(body: QueryIn, request: Request):
    ctx = await _prepare_query_context(body, request)

    s = ctx["s"]
    eng: RAGEngineQdrant = ctx["eng"]
    redis_store: RedisStore = ctx["redis_store"]
    Ids = ctx["Ids"]
    original_query = ctx["original_query"]

    try:
        result = eng.answer_query(
            params=get_answer_query_params(ctx=ctx, body=body)
        )

        payload = _build_payload(
            params=get_build_payload_params(ctx=ctx, result=result, query_result=result)
        )

        if redis_store is not None:
            try:
                await redis_store.append_turn(
                    app_id=Ids["app_id"],
                    user_id=Ids["user_id"],
                    session_id=Ids["session_id"],
                    question=body.query,
                    answer=str(result.get("answer", "")),
                )
            except Exception as e:
                await redis_store.add_log(f"[Redis] append_turn failed: {e}")

            await redis_store.add_result(payload)

        return payload

    except Exception as e:
        if redis_store is not None:
            await redis_store.add_log(f"[ERROR] query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/query_simple")
async def run_query_simple(body: QueryIn, request: Request):
    ctx = await _prepare_query_context(body, request)

    s = ctx["s"]
    eng: RAGEngineQdrant = ctx["eng"]
    redis_store: RedisStore = ctx["redis_store"]
    Ids = ctx["Ids"]
    original_query = ctx["original_query"]

    try:
        result = eng.answer_query(
            params=get_answer_query_params(ctx=ctx, body=body)
        )

        payload = _build_payload(
            params=get_build_payload_params(ctx=ctx, result=result, query_result=result)
        )

        if redis_store is not None:
            try:
                await redis_store.append_turn(
                    app_id=Ids["app_id"],
                    user_id=Ids["user_id"],
                    session_id=Ids["session_id"],
                    question=body.query,
                    answer=str(result.get("answer", "")),
                )
            except Exception as e:
                await redis_store.add_log(f"[Redis] append_turn failed: {e}")

            await redis_store.add_result(payload)

        # return payload
        return {
            "answer": str(result.get("answer", "")),
            "session_id": Ids["session_id"],
            "user_id": Ids["user_id"],
        }
    
    except Exception as e:
        if redis_store is not None:
            await redis_store.add_log(f"[ERROR] query_simple: {e}")
        raise HTTPException(status_code=500, detail=str(e))    

@router.post("/query_stream")
async def run_query_stream(body: QueryIn, request: Request):
    ctx = await _prepare_query_context(body, request)

    s = ctx["s"]
    eng: RAGEngineQdrant = ctx["eng"]
    redis_store = ctx["redis_store"]
    Ids = ctx["Ids"]
    original_query = ctx["original_query"]

    try:
        plan = eng.answer_query(
            params=get_answer_query_params(ctx=ctx, body=body)
        )
    except Exception as _plan_err:
        _err_msg = str(_plan_err)
        if redis_store is not None:
            await redis_store.add_log(f"[ERROR] query_stream: {_err_msg}")
        async def _err_gen():
            yield f"event: error\ndata: {json.dumps({'message': _err_msg})}\n\n"
        return StreamingResponse(_err_gen(), media_type="text/event-stream")

    async def event_gen():
        try:
            answer_parts = []

            if plan.get("no_hits"):
                answerStr = "No retrieved data. Build the index first."
                result = {"answer": answerStr, "context": "", "hits": [], "selected": [], "latency": 0.0}

                payload = _build_payload(
                    params=get_build_payload_params(ctx=ctx, result=result, query_result=plan)
                )

                yield f"event: token\ndata: {json.dumps({'t': answerStr})}\n\n"
                yield f"event: done\ndata: {json.dumps(payload)}\n\n"

                if redis_store is not None:
                    await redis_store.add_result(payload)
                return

            prompt = plan["prompt"]

            for chunk in eng.chat_stream(prompt):
                if await request.is_disconnected():
                    break
                answer_parts.append(chunk)
                yield f"event: token\ndata: {json.dumps({'t': chunk})}\n\n"
                await asyncio.sleep(0)

            answerStr = "".join(answer_parts)

            result = {
                "answer": answerStr,
                "context": plan.get("context", ""),
                "hits": plan.get("hits", []),
                "selected": plan.get("selected", []),
                "latency": 0.0,
                "collection": plan.get("collection"),
                "rewrite_query": plan.get("rewrite_query", ""),
                "query": plan.get("query", ""),
            }

            payload = _build_payload(
                params=get_build_payload_params(ctx=ctx, result=result, query_result=plan)
            )

            if redis_store is not None:
                try:
                    await redis_store.append_turn(
                        app_id=Ids["app_id"],
                        user_id=Ids["user_id"],
                        session_id=Ids["session_id"],
                        question=plan.get("query", ""),
                        answer=str(result.get("answer", "")),
                    )
                except Exception as e:
                    await redis_store.add_log(f"[Redis] append_turn failed: {e}")

                await redis_store.add_result(payload)

            yield f"event: done\ndata: {json.dumps(payload)}\n\n"

        except Exception as _stream_err:
            if redis_store is not None:
                try:
                    await redis_store.add_log(f"[ERROR] query_stream event_gen: {_stream_err}")
                except Exception:
                    pass
            yield f"event: error\ndata: {json.dumps({'message': str(_stream_err)})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.post("/query_image_stream")
async def run_query_image_stream(
    request: Request,
    image: UploadFile = File(...),
    query: str = Form(""),
    app_id: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    collection_prefix: Optional[str] = Form(None),
    topk_retrieve: Optional[int] = Form(None),
    topk_use: Optional[int] = Form(None),
):
    """Search by an uploaded image using multi-vector (ColPali/ColQwen) embeddings."""
    s = _get_state_settings(request)
    eng = _get_engine(request)
    redis_store = get_redis(request)

    image_bytes = await image.read()

    top_k = topk_retrieve or _safe_int(s.get("topk_retrieve", 10), 10)
    top_k_use = topk_use or _safe_int(s.get("topk_use", 5), 5)
    col_prefix = collection_prefix or s.get("collection_prefix", "")
    resolved_app_id = (app_id or s.get("app_id") or "default").strip()
    resolved_session_id = (session_id or s.get("session_id") or "default").strip()
    resolved_user_id = (user_id or s.get("user_id") or "anonymous").strip()

    async def event_gen():
        try:
            if not eng._is_multivector_image_provider():
                msg = "Image search requires colpali or colqwen embedding provider. Change embedding_provider in Settings."
                yield f"event: error\ndata: {json.dumps({'message': msg})}\n\n"
                return

            from PIL import Image as PILImage
            import io

            pil_image = PILImage.open(io.BytesIO(image_bytes))

            hits = eng.search_by_image(
                image=pil_image,
                top_k=top_k,
                collection_prefix=col_prefix,
            )

            top_hits = hits[:top_k_use]

            if not hits:
                answer = "No similar images found. Make sure you have built the index first."
            else:
                lines = [f"Found {len(top_hits)} similar image(s):"]
                for h in top_hits:
                    lines.append(f"- {h['source_file']} (score: {h['score']:.3f})")
                answer = "\n".join(lines)

            result = {
                "answer": answer,
                "hits": hits,
                "selected": top_hits,
                "collection": eng.collection_name,
                "query": query or "[image query]",
                "rewrite_query": "",
            }
            payload = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "query": query or "[image query]",
                "answer": answer,
                "result": result,
                "Ids": {
                    "app_id": resolved_app_id,
                    "user_id": resolved_user_id,
                    "session_id": resolved_session_id,
                },
            }

            if redis_store:
                await redis_store.add_result(payload)

            yield f"event: token\ndata: {json.dumps({'t': answer})}\n\n"
            yield f"event: done\ndata: {json.dumps(payload)}\n\n"

        except Exception as e:
            if redis_store:
                try:
                    await redis_store.add_log(f"[ERROR] query_image_stream: {e}", "ERROR")
                except Exception:
                    pass
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"

    top_k = topk_retrieve or _safe_int(s.get("topk_retrieve", 10), 10)
    top_k_use = topk_use or _safe_int(s.get("topk_use", 5), 5)
    col_prefix = collection_prefix or s.get("collection_prefix", "")
    resolved_app_id = (app_id or s.get("app_id") or "default").strip()
    resolved_session_id = (session_id or s.get("session_id") or "default").strip()
    resolved_user_id = (user_id or s.get("user_id") or "anonymous").strip()

    async def event_gen():
        try:
            if not eng._is_multivector_image_provider():
                msg = "Image search requires colpali or colqwen embedding provider. Change embedding_provider in Settings."
                yield f"event: error\ndata: {json.dumps({'message': msg})}\n\n"
                return

            from PIL import Image as PILImage
            import io

            pil_image = PILImage.open(io.BytesIO(image_bytes))

            hits = eng.search_by_image(
                image=pil_image,
                top_k=top_k,
                collection_prefix=col_prefix,
            )

            top_hits = hits[:top_k_use]

            if not hits:
                answer = "No similar images found. Make sure you have built the index first."
            else:
                lines = [f"Found {len(top_hits)} similar image(s):"]
                for h in top_hits:
                    lines.append(f"- {h['source_file']} (score: {h['score']:.3f})")
                answer = "\n".join(lines)

            result = {
                "answer": answer,
                "hits": hits,
                "selected": top_hits,
                "collection": eng.collection_name,
                "query": query or "[image query]",
                "rewrite_query": "",
            }
            payload = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "query": query or "[image query]",
                "answer": answer,
                "result": result,
                "Ids": {
                    "app_id": resolved_app_id,
                    "user_id": resolved_user_id,
                    "session_id": resolved_session_id,
                },
            }

            if redis_store:
                await redis_store.add_result(payload)

            yield f"event: token\ndata: {json.dumps({'t': answer})}\n\n"
            yield f"event: done\ndata: {json.dumps(payload)}\n\n"

        except Exception as e:
            if redis_store:
                try:
                    await redis_store.add_log(f"[ERROR] query_image_stream: {e}", "ERROR")
                except Exception:
                    pass
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
   
@router.post("/query_async")
async def run_query_async(request: Request, body: QueryIn):
    ctx = await _prepare_query_context(body, request)
    eng: RAGEngineQdrant = ctx["eng"]

    redis_store: RedisStore = ctx["redis_store"]

    loop = asyncio.get_running_loop()

    def task():
        result = eng.answer_query(
            params=get_answer_query_params(ctx=ctx, body=body))
        
        payload = _build_payload(
            params=get_build_payload_params(ctx=ctx, result=result, query_result=result))

        # Schedule async Redis write on the ORIGINAL loop
        asyncio.run_coroutine_threadsafe(
            redis_store.add_result(payload),
            loop,
        ) 

        return payload

    return create_job("query", task) #, log_fn=log)

@router.get("/query_async/{job_id}")
def get_query_async(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

@router.get("/results")
async def results(request: Request, limit: int = 100, offset: int = 0):
    redis_store = get_redis(request)
    return await redis_store.get_results_async(limit=limit, offset=offset)


@router.delete("/results")
async def results_clear(request: Request):
    redis_store = get_redis(request)
    await redis_store.clear_results_async()
    await redis_store.add_log("Results cleared.")
    return {"ok": True}


@router.get("/logs")
async def logs(request: Request, limit: int = 200, offset: int = 0):
    redis_store = get_redis(request)
    return await redis_store.get_logs_async(limit=limit, offset=offset)


@router.delete("/logs")
async def logs_clear(request: Request):
    redis_store = get_redis(request)
    await redis_store.clear_logs()
    await redis_store.add_log("Logs cleared.")
    return {"ok": True}


@router.get("/models/main/{provider}")
def models_main(provider: str):
    p = (provider or "").strip().lower()
    if p == "ollama":
        return {"provider": p, "models": CHAT_MODELS_OLLAMA}
    if p == "openai":
        return {"provider": p, "models": CHAT_MODELS_OPENAI}
    if p == "gemini":
        return {"provider": p, "models": CHAT_MODELS_GEMINI}
    return {"provider": p, "models": []}


@router.get("/models/embedding/{provider}")
def models_embedding(provider: str):
    p = (provider or "").strip().lower()
    if p == "ollama":
        return {"provider": p, "models": EMBEDDING_MODELS_OLLAMA}
    if p == "openai":
        return {"provider": p, "models": EMBEDDING_MODELS_OPENAI}
    if p == "gemini":
        return {"provider": p, "models": EMBEDDING_MODELS_GEMINI}
    if p == "colpali":
        return {"provider": p, "models": EMBEDDING_MODELS_COLPALI}
    if p == "colqwen":
        return {"provider": p, "models": EMBEDDING_MODELS_COLQWEN}
    return {"provider": p, "models": []}

def _resolve_ids_and_history(body: QueryIn, settings: Dict[str, Any]): # -> Dict[str, Any]:
    app_id = (body.app_id or settings.get("app_id") or "default").strip()
    user_id = (body.user_id or settings.get("user_id") or "anonymous").strip()
    session_id = (body.session_id or settings.get("session_id") or "default").strip()

    history_turns = body.history_turns
    if history_turns is None:
        history_turns = int(settings.get("history_turns", 5))
    history_turns = max(0, min(int(history_turns), 50))

    # Rewrite history controls (must be <= history_turns)
    history_rewrite_turns = body.history_rewrite_turns
    if history_rewrite_turns is None:
        # Default to using the same history size as the answer prompt.
        history_rewrite_turns = int(settings.get("history_rewrite_turns", history_turns))
    history_rewrite_turns = max(0, min(int(history_rewrite_turns), history_turns))

    history_max_turns = body.history_max_turns
    if history_max_turns is None:
        history_max_turns = int(settings.get("history_max_turns", 2000))
    history_max_turns = max(0, int(history_max_turns))

    history_ttl_seconds = body.history_ttl_seconds
    if history_ttl_seconds is None:
        history_ttl_seconds = int(settings.get("history_ttl_seconds", 0))
    history_ttl_seconds = max(0, int(history_ttl_seconds))

    return (
        app_id,
        session_id,
        user_id,
        history_turns,
        history_rewrite_turns,
        history_ttl_seconds,
        history_max_turns,
    )
