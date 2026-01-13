from __future__ import annotations

# import sys
# from pathlib import Path


# # Project root = folder that contains default_config.py (one level above /backend)
# PROJECT_ROOT_API = Path(__file__).resolve().parents[2]
# if str(PROJECT_ROOT_API) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT_API))

# from backend.core.engine_factory import make_engine

from fastapi import FastAPI
# from fastapi.responses import HTMLResponse
import redis as redis_sync
# from fastapi.openapi.docs import get_swagger_ui_html
# from fastapi.responses import HTMLResponse
import redis.asyncio as redis
from fastapi.middleware.cors import CORSMiddleware

# from RAG_API_Clean.core.settings_store import APP_TITLE

# from RAG_API_Clean.core.settings_store import APP_TITLE, load_settings, load_env_from_settings
# from RAG_API_Clean.core.memory_store import log, set_redis_client
# from RAG_API_Clean.app.api import router, PROJECT_ROOT_API
# from RAG_API_GUI.default_config import DEFAULT_REDIS_STORE
# from RAG_API_GUI.default_config import DEFAULT_REDIS_STORE
# from RAG.RAG_API_GUI.default_config import DEFAULT_REDIS_STORE
from app.api import router #, PROJECT_ROOT_API
from app.history_api import router as history_router
from backend.app.app_state import get_redis_by_app
from backend.app.project_root import PROJECT_ROOT_API
from backend.core.redis_store import RedisStore, build_redis_store
from core.engine_factory import make_engine
# from core.memory_store import build_redis_store, log, set_redis_client
from core.settings_store import APP_TITLE, load_settings, load_env_from_settings

import redis.asyncio as redis_async

from default_config import DEFAULT_REDIS_STORE


# app = FastAPI(title=APP_TITLE)

# app = FastAPI()

app = FastAPI(
    # filter = True,
    title=APP_TITLE,
    version="0.1.0",
    swagger_ui_parameters={
        "filter": True        
    },
)

# app = FastAPI(title=APP_TITLE, docs_url="/redoc", redoc_url="/redoc", swagger_ui=None)  # Or docs_url="/docs" and redirect

# @app.get("/docs1", include_in_schema=False)
# async def custom_swagger_ui_html():
#     return get_swagger_ui_html(
#         openapi_url=app.openapi_url,
#         title=app.title + " - Swagger UI",
#         swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js",
#         swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css",
#         swagger_ui_parameters={
#             "dom_id": "#swagger-ui",
#             "layout": "BaseLayout",
#             "deepLinking": True,
#             "filter": True  # Enables the built-in filter input (hides until you type)
#         }
#     )

# @app.get("/docs", include_in_schema=False)
# async def custom_swagger_ui_html():
#     return HTMLResponse("""
#     <!doctype html>
#     <html lang="en">
#     <head>
#         <meta charset="utf-8">
#         <title>Swagger UI with Search</title>
#         <link rel="stylesheet" type="text/css" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
#     </head>
#     <body>
#         <div id="swagger-ui"></div>
#         <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
#         <!-- Removed standalone preset script (not needed and causes issues in v5) -->

#         <script>
#         window.onload = function() {
#             const SearchPlugin = () => {
#                 return {
#                     afterLoad: function(system) {
#                         const observer = new MutationObserver(() => {
#                             const container = document.querySelector("#swagger-ui > section > div.swagger-ui > div:nth-child(2) > div.scheme-container");
#                             if (container && !document.getElementById('endpoint-search')) {
#                                 const searchBar = document.createElement("div");
#                                 searchBar.id = "search-container";
#                                 searchBar.style.margin = "20px 0";
#                                 searchBar.style.padding = "0 20px";

#                                 const searchInput = document.createElement("input");
#                                 searchInput.type = "text";
#                                 searchInput.id = "endpoint-search";
#                                 searchInput.placeholder = "Search by endpoint path or summary...";
#                                 searchInput.style.width = "100%";
#                                 searchInput.style.padding = "10px";
#                                 searchInput.style.boxSizing = "border-box";
#                                 searchInput.style.marginBottom = "10px";
#                                 searchInput.oninput = filterEndpoints;

#                                 searchBar.appendChild(searchInput);
#                                 container.after(searchBar);
#                                 observer.disconnect();
#                             }
#                         });
#                         observer.observe(document.body, { childList: true, subtree: true });
#                     }
#                 };
#             };

#             function filterEndpoints() {
#                 const input = document.getElementById('endpoint-search').value.toLowerCase();
#                 const operations = document.querySelectorAll('.opblock');

#                 operations.forEach((operation) => {
#                     const summary = operation.querySelector('.opblock-summary-description')?.textContent.toLowerCase() || '';
#                     const path = operation.querySelector('.opblock-summary-path')?.textContent.toLowerCase() || '';

#                     if (input === '' || summary.includes(input) || path.includes(input)) {
#                         operation.style.display = '';
#                     } else {
#                         operation.style.display = 'none';
#                     }
#                 });
#             }

#             const ui = SwaggerUIBundle({
#                 url: "/openapi.json",
#                 dom_id: '#swagger-ui',
#                 deepLinking: true,
#                 presets: [
#                     SwaggerUIBundle.presets.apis
#                     // No StandalonePreset needed
#                 ],
#                 plugins: [
#                     SearchPlugin
#                 ],
#                 layout: "BaseLayout"  // Default layout - works perfectly with CDN
#             });
#         };
#         </script>
#     </body>
#     </html>
#     """)

# @app.on_event("startup")
# def on_startup():
#     print("_startup 2")
#     s = load_settings(PROJECT_ROOT_API)
#     load_env_from_settings(PROJECT_ROOT_API, s)
#     log(f"API started. Settings loaded from {PROJECT_ROOT_API / 'rag_settings.json'}")
#     log(f"Qdrant={s.get('qdrant_url')} prefix={s.get('collection_prefix')}")
#     log(f"Providers: main={s.get('main_provider')} embedding={s.get('embedding_provider')} translate={s.get('translate_provider')}")
#     log(f"Models: embedding={s.get('embedding_model')} main={s.get('main_model')} translate={s.get('translate_model')}")

# async def log_redis(app, msg: str):
#     store = getattr(app.state, DEFAULT_REDIS_STORE, None)
#     if store:
#         await store.add_log(msg)

# def get_redis(app) -> RedisStore | None:
#     return getattr(app.state, DEFAULT_REDIS_STORE, None)

# async def log_redis(app, msg: str):
#     store =  get_redis(app) #getattr(app.state, DEFAULT_REDIS_STORE, None)
#     if not store:
#         raise RuntimeError("RedisStore not initialized, cannot log")
#     await store.add_log(msg)

async def log_redis(app, msg: str):
    store = get_redis_by_app(app) #getattr(app.state, DEFAULT_REDIS_STORE, None)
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

        # await log_redis(app, f"API started. Settings loaded from {PROJECT_ROOT_API / 'rag_settings.json'}")
        # await log_redis(app, f"Qdrant={s.get('qdrant_url')} prefix={s.get('collection_prefix')}")
        # await log_redis(app, f"Providers: main={s.get('main_provider')} embedding={s.get('embedding_provider')} translate={s.get('translate_provider')}")
        # await log_redis(app, f"Models: embedding={s.get('embedding_model')} main={s.get('main_model')} translate={s.get('translate_model')}")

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
            await log_redis(app, f"[Redis] Unreachable: {e}")
            app.state.redis = None
            app.state.redis_store = None
            return     
           
        # 2) Create RedisStore wrapper (high-level business logic)
        # app.state.redis_store = await build_redis_store(s, client=app.state.redis)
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

        # app.state.redis = redis.from_url(redis_url, decode_responses=True)        # async (history)
        # app.state.redis_sync = redis_sync.from_url(redis_url, decode_responses=True)  # sync (logs/results)        
        # set_redis_client(app.state.redis, prefix="rag")
        # # ping to validate connection (doesn't crash app if redis is down)

        # redis_store = await build_redis_store(s)
        # app.state.redis_store = redis_store       
        # app.state.redis_store = await build_redis_store(settings)
 
        try:
            # await app.state.redis_store.client.ping()
            await log_redis(app, "[Redis] Connected OK: {redis_url}")
        except Exception as e:
            await log_redis(app, f"[Redis] Unreachable: {e}")
            app.state.redis_store = None
    except Exception as e:
        app.state.redis = None
        app.state.redis_store = None        
        # app.state.redis_store = None
        # set_redis_client(None)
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

# @app.on_event("shutdown")
# async def _shutdown():
#     rs = getattr(app.state, DEFAULT_REDIS_STORE, None)
#     if rs is not None:
#         await rs.close()

# @app.on_event("shutdown")
# async def _shutdown():
#     redis_store  = getattr(app.state, DEFAULT_REDIS_STORE, None)
#     if redis_store is not None:
#         try:
#             await redis_store.close()
#         except Exception:
#             pass
    # optional: close connections gracefully
    # try:
    #     if getattr(app.state, DEFAULT_REDIS_STORE, None):
    #         app.state.redis.close()
    # except Exception:
    #     pass    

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

