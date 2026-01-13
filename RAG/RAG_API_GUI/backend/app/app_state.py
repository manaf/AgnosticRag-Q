# ------------------------------
# Cached settings/engine helpers
# ------------------------------
from fastapi import Request
from backend.app.project_root import PROJECT_ROOT_API
from backend.core.engine_factory import make_engine
from backend.core.redis_store import RedisStore
from backend.core.settings_store import load_settings
from default_config import DEFAULT_REDIS_STORE


def _get_state_settings(request: Request) -> dict:
    """Return cached settings from app.state; if missing, load from disk."""
    s = getattr(request.app.state, "settings", None)
    if not s:
        s = load_settings(PROJECT_ROOT_API)
        request.app.state.settings = s
    return s

def _rebuild_engine(request: Request, settings: dict):
    # rebuild engine with new settings
    eng = make_engine(PROJECT_ROOT_API, settings)
    request.app.state.engine = eng

def _get_engine(request: Request):
    eng = getattr(request.app.state, "engine", None)
    if not eng:
        s = _get_state_settings(request)
        eng = make_engine(PROJECT_ROOT_API, s)
        request.app.state.engine = eng
    return eng

# def get_redis(request: Request) -> RedisStore | None:
#     return getattr(request.app.state, DEFAULT_REDIS_STORE, None)

# def get_store(request: Request) -> RedisStore | None:
#     return request.app.state.redis_store

def get_redis(request: Request) -> RedisStore | None:
    return getattr(request.app.state, DEFAULT_REDIS_STORE, None)

def get_redis_client(request: Request):
    store = get_redis(request)
    return store.client if store else None