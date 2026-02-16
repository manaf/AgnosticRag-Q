from __future__ import annotations

from fastapi import FastAPI
# import redis as redis_sync

# import redis.asyncio as redis
from fastapi.middleware.cors import CORSMiddleware

from app.api import router #, PROJECT_ROOT_API
from app.history_api import router as history_router
from app.app_state import get_redis_by_app
from app.project_root import PROJECT_ROOT_API
from core.redis_store import build_redis_store
from core.engine_factory import make_engine
from core.settings_store import APP_TITLE, load_settings, load_env_from_settings

import redis.asyncio as redis_async

from default_config import DEFAULT_REDIS_STORE


app = FastAPI(
    title=APP_TITLE,
    version="0.1.0",
    swagger_ui_parameters={
        "filter": True        
    },
)

async def log_redis(app, msg: str):
    store = get_redis_by_app(app)
    if store:
        await store.add_log(msg)

# Redis client (optional, used for RAG history + logs/results if you wire them)
@app.on_event("startup")
async def _startup():
    try:
        print("_startup 1")
        s = load_settings(PROJECT_ROOT_API)

        # Load .env (if any)
        try:
            load_env_from_settings(PROJECT_ROOT_API, s)
        except Exception:
            pass

        app.state.settings = s
        app.state.engine = make_engine(PROJECT_ROOT_API, s)

        redis_url = s.get("redis_url") or "redis://localhost:6379/0"

        # 1) Create the async Redis connection pool (low-level)
        try:
            app.state.redis = redis_async.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            )
            await app.state.redis.ping()
        except Exception as e:
            # await log_redis(app, f"[Redis] Unreachable: {e}")
            print(f"[Redis] Unreachable: {e}")
            app.state.redis = None
            app.state.redis_store = None
            return     
           
        # 2) Create RedisStore wrapper (high-level business logic)
        store_key = (s.get("redis_store") or "").strip() or DEFAULT_REDIS_STORE
        store = await build_redis_store(s, client=app.state.redis)

        # Keep backward-compat: always expose as app.state.redis_store
        app.state.redis_store = store
        setattr(app.state, store_key, store)
        if store_key != DEFAULT_REDIS_STORE:
            setattr(app.state, DEFAULT_REDIS_STORE, store)

        if store is None:
            await log_redis(app, "[Redis] Store init failed")
            # Option: keep app.state.redis alive, or close it.
            # I suggest closing to keep things consistent:
            try:
                await app.state.redis.aclose()
            except Exception:
                pass
            app.state.redis = None
            return

        await log_redis(app, f"[Redis] Connected OK: {redis_url}")

        await log_redis(app, f"API started. Settings loaded from {PROJECT_ROOT_API / 'rag_settings.json'}")
        await log_redis(app, f"Qdrant={s.get('qdrant_url')} prefix={s.get('collection_prefix')}")
        await log_redis(app, f"Providers: main={s.get('main_provider')} embedding={s.get('embedding_provider')} translate={s.get('translate_provider')}")
        await log_redis(app, f"Models: embedding={s.get('embedding_model')} main={s.get('main_model')} translate={s.get('translate_model')}")

        try:
            await log_redis(app, f"[Redis] Connected OK: {redis_url}")
        except Exception as e:
            await log_redis(app, f"[Redis] Unreachable: {e}")
            app.state.redis_store = None
    except Exception as e:
        app.state.redis = None
        app.state.redis_store = None        
        await log_redis(app, f"[Redis] Init error: {e}")


@app.on_event("shutdown")
async def _shutdown():
    r = getattr(app.state, DEFAULT_REDIS_STORE, None)
    if r is not None:
        try:
            await r.aclose()
        except Exception:
            pass
    app.state.redis = None
    app.state.redis_store = None


# Optional: CORS (useful for frontends)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, tags=["settings"])
app.include_router(history_router, tags=["History"])

