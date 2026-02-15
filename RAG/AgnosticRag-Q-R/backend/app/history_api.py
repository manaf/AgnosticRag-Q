from fastapi import APIRouter, Query, Request
from backend.app.app_state import _get_state_settings, get_redis


router = APIRouter(prefix="/history", tags=["History"])


@router.get("")
async def get_history(
    request: Request,
    app_id: str = Query(""),
    user_id: str = Query(""),
    session_id: str = Query(""),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    newest_first: bool = Query(False),
):
    settings = _get_state_settings(request)
    redis_store = get_redis(request)

    app_id = (app_id or settings.get("app_id") or "default").strip()
    user_id = (user_id or settings.get("user_id") or "anonymous").strip()
    session_id = (session_id or settings.get("session_id") or "default").strip()

    result = await redis_store.history_get(
        app_id=app_id, user_id=user_id, session_id=session_id,
        limit=limit, offset=offset, newest_first=newest_first
    )
    return result

@router.get("/last")
async def get_history_last(
    request: Request,
    app_id: str = Query(""),
    user_id: str = Query(""),
    session_id: str = Query(""),
    n: int = Query(5, ge=0, le=50),
):
    settings = _get_state_settings(request)
    redis_store = get_redis(request)
    
    app_id = (app_id or settings.get("app_id") or "default").strip()
    user_id = (user_id or settings.get("user_id") or "anonymous").strip()
    session_id = (session_id or settings.get("session_id") or "default").strip()

    items = await redis_store.get_last_turns(
        app_id=app_id, user_id=user_id, session_id=session_id, n=n
    )
    return {"n": n, "items": items}

@router.post("/clear")
async def clear_history(
    request: Request,
    app_id: str = Query("rag_api"),
    user_id: str = Query("anon"),
    session_id: str = Query("default"),
):
    redis_store = get_redis(request)
    await redis_store.history_clear(app_id=app_id, user_id=user_id, session_id=session_id)
    return {"ok": True}
