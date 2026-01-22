# ------------------------------
# Cached settings/engine helpers
# ------------------------------
from fastapi import Request
from backend.app.project_root import PROJECT_ROOT_API
from backend.core.engine_factory import make_engine
from backend.core.redis_store import RedisStore, build_redis_store
from backend.core.settings_store import load_settings
from default_config import DEFAULT_REDIS_STORE, REDIS_ATTR_PREFIX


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

def get_redis_by_app(app) -> RedisStore | None:
    return getattr(app.state, DEFAULT_REDIS_STORE, None)

def get_redis_client(request: Request):
    store = get_redis(request)
    return store.client if store else None


async def rebuild_and_bind_redis_store(app, settings: dict):
    # Build store using current low-level client
    store = await build_redis_store(settings, client=app.state.redis)

    store_key = (settings.get("redis_store") or "").strip() or DEFAULT_REDIS_STORE

    # Clean previous configured attribute (if any)
    old_key = getattr(app.state, REDIS_ATTR_PREFIX, None)
    if old_key and hasattr(app.state, old_key) and old_key != store_key:
        try:
            delattr(app.state, old_key)
        except Exception:
            pass

    # Bind new store
    app.state.redis_store = store
    setattr(app.state, store_key, store)

    # Keep default alias for backward compat
    if store_key != DEFAULT_REDIS_STORE:
        setattr(app.state, DEFAULT_REDIS_STORE, store)

    # Remember current configured name
    setattr(app.state, REDIS_ATTR_PREFIX, store_key)

    return store