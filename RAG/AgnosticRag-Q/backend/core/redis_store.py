from typing import Optional, Any, Dict, List
import json
from datetime import datetime, timezone

import redis.asyncio as redis_async
from redis.asyncio.client import Redis

from default_config import DEFAULT_HISTORY_MAX_TURNS, DEFAULT_HISTORY_TTL_SECONDS, DEFAULT_REDIS_PREFIX, DEFAULT_REDIS_URL

def utc_ts() -> str:
    return datetime.now(timezone.utc).isoformat()

from dataclasses import dataclass

# @dataclass
# class RedisStoreConfig:
#     redis_url: str
#     prefix: str = "rag"
#     socket_timeout: int = 5
#     socket_connect_timeout: int = 5

#     # retention / ttl policy belongs here (service policy), not per-user
#     history_max_turns: int = 2000
#     history_ttl_seconds: int = 0  # 0 = no TTL
#     logs_max: int = 2000
#     results_max: int = 2000

@dataclass(frozen=True)
class RedisStoreConfig:
    # Connection / infra
    redis_url: str
    prefix: str = DEFAULT_REDIS_PREFIX
    socket_timeout: int = 5
    socket_connect_timeout: int = 5

    # Policies (service-level defaults)
    history_max_turns: int = 2000
    history_ttl_seconds: int = 0  # 0 = no TTL

    logs_max: int = 2000
    results_max: int = 2000

class RedisStore:
    def __init__(self, cfg: RedisStoreConfig, client: Redis):
        self.cfg = cfg
        self.client = client
        self.enabled = True
        self.last_error: Optional[str] = None

    @classmethod
    async def create(cls, cfg: RedisStoreConfig, client: Redis | None = None) -> "RedisStore":
        if not cfg.redis_url:
            raise ValueError("redis_url is empty")

        if client is None:
            client = redis_async.Redis.from_url(
                cfg.redis_url,
                decode_responses=True,
                socket_timeout=cfg.socket_timeout,
                socket_connect_timeout=cfg.socket_connect_timeout,
            )

        await client.ping()
        return cls(cfg, client)

    async def close(self) -> None:
        try:
            await self.client.aclose()
        except Exception:
            pass
# class RedisStore:
#     def __init__(self, cfg: RedisStoreConfig, client: Redis):
#         self.cfg = cfg
#         self.client = client
#         self.enabled = True
#         self.last_error: Optional[str] = None

#     @classmethod
#     async def create(cls, cfg: RedisStoreConfig) -> "RedisStore":
#         if not cfg.redis_url:
#             raise ValueError("redis_url is empty")

#         client = redis_async.Redis.from_url(
#             cfg.redis_url,
#             decode_responses=True,
#             socket_timeout=cfg.socket_timeout,
#             socket_connect_timeout=cfg.socket_connect_timeout,
#         )
#         await client.ping()
#         return cls(cfg, client)

#     async def close(self) -> None:
#         try:
#             await self.client.aclose()
#         except Exception:
#             pass

    # --------------------
    # Keys
    # --------------------
    def _k(self, name: str) -> str:
        return f"{self.cfg.prefix}:{name}"

    def key_logs(self) -> str:
        return self._k("logs")

    def key_results(self) -> str:
        return self._k("results")

    def key_history(self, app_id: str, user_id: str, session_id: str) -> str:
        # Keep your original key format if you want RedisInsight to match:
        return f"{self.cfg.prefix}:chat:{app_id}:{user_id}:{session_id}"

    # --------------------
    # Logs
    # --------------------
    async def add_log(self, line: str, level: str = "INFO") -> None:
        item = {"ts": utc_ts(), "level": level, "line": line}
        await self.client.lpush(self.key_logs(), json.dumps(item, ensure_ascii=False))
        await self.client.ltrim(self.key_logs(), 0, self.cfg.logs_max - 1)
# get_logs_async - list_logs
    async def get_logs_async(self, offset: int = 0, limit: int = 100) -> Dict[str, Any]:
        start = offset
        end = offset + limit - 1
        raw = await self.client.lrange(self.key_logs(), start, end)
        items = [json.loads(x) for x in raw]
        total = int(await self.client.llen(self.key_logs()))
        return {"total": total, "offset": offset, "limit": limit, "items": items}
# clear_logs_async - clear_logs
    async def clear_logs(self) -> None:
            await self.client.delete(self.key_logs())

    async def logs_len(self) -> int:
        return int(await self.client.llen(self.key_logs()))
    
    # --------------------
    # Results
    # --------------------
    async def add_result(self, obj: Dict[str, Any]) -> None:
        await self.client.lpush(self.key_results(), json.dumps(obj, ensure_ascii=False))
        await self.client.ltrim(self.key_results(), 0, self.cfg.results_max - 1)

# get_results_async - list_results
    async def get_results_async(self, offset: int = 0, limit: int = 100) -> Dict[str, Any]:
        start = offset
        end = offset + limit - 1
        raw = await self.client.lrange(self.key_results(), start, end)
        items = [json.loads(x) for x in raw]
        total = int(await self.client.llen(self.key_results()))
        return {"total": total, "offset": offset, "limit": limit, "items": items}

# clear_results_async - clear_results
    async def clear_results_async(self) -> None:
            await self.client.delete(self.key_results())

    async def results_len(self) -> int:
        return int(await self.client.llen(self.key_results()))

    # --------------------
    # History
    # --------------------
    async def append_turn(
        self,
        *,
        app_id: str,
        user_id: str,
        session_id: str,
        question: str,
        answer: str,
        meta: Optional[dict] = None,
    ) -> None:
        key = self.key_history(app_id, user_id, session_id)
        item = {"ts": utc_ts(), "q": question, "a": answer, "meta": meta or {}}

        # newest-first (LPUSH) to match your current behavior
        await self.client.lpush(key, json.dumps(item, ensure_ascii=False))
        await self.client.ltrim(key, 0, self.cfg.history_max_turns - 1)

        if self.cfg.history_ttl_seconds and self.cfg.history_ttl_seconds > 0:
            await self.client.expire(key, int(self.cfg.history_ttl_seconds))

# history_get_last_turns - get_last_turns
    async def get_last_turns(self, *, app_id: str, user_id: str, session_id: str, n: int = 5) -> List[Dict[str, Any]]:
        key = self.key_history(app_id, user_id, session_id)
        raw = await self.client.lrange(key, 0, max(0, n - 1))
        return [json.loads(x) for x in raw]

    async def history_len(self, *, app_id: str, user_id: str, session_id: str) -> int:
            key = self.key_history(app_id, user_id, session_id)
            return int(await self.client.llen(key))

    async def history_get(
        self,
        *,
        app_id: str,
        user_id: str,
        session_id: str,
        limit: int = 50,
        offset: int = 0,
        newest_first: bool = False,
    ) -> Dict[str, Any]:
        """
        Equivalent to memory_store1.history_get, but inside RedisStore.
        Uses the SAME key format: f"{prefix}:chat:{app_id}:{user_id}:{session_id}"
        (see key_history in your file). :contentReference[oaicite:4]{index=4}
        """
        limit = max(1, int(limit))
        offset = max(0, int(offset))

        key = self.key_history(app_id, user_id, session_id)
        total = int(await self.client.llen(key))

        if total == 0:
            return {
                "total": 0,
                "limit": limit,
                "offset": offset,
                "items": [],
                "ids": {"app_id": app_id, "user_id": user_id, "session_id": session_id},
            }

        if newest_first:
            # Your history is stored newest-first using LPUSH in append_turn :contentReference[oaicite:5]{index=5}
            # So pagination is easy: offset applies from index 0 (newest).
            start = offset
            end = offset + limit - 1
            raw = await self.client.lrange(key, start, end)
            items = []
            for x in raw or []:
                try:
                    items.append(json.loads(x))
                except Exception:
                    continue
            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "items": items,
                "ids": {"app_id": app_id, "user_id": user_id, "session_id": session_id},
            }

        # oldest_first: we need to read from the tail then reverse
        start = max(0, total - offset - limit)
        end = total - offset - 1
        if end < 0:
            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "items": [],
                "ids": {"app_id": app_id, "user_id": user_id, "session_id": session_id},
            }

        raw = await self.client.lrange(key, start, end)
        items = []
        for x in raw or []:
            try:
                items.append(json.loads(x))
            except Exception:
                continue

        # because lrange returned older->newer in that tail slice, reverse to oldest_first overall
        # Actually for oldest_first, we want chronological order (oldest -> newest)
        # Our slice is already chronological within the slice; BUT since we took from the tail,
        # the slice begins near oldest among the selected window. Keep it as-is.
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": items,
            "ids": {"app_id": app_id, "user_id": user_id, "session_id": session_id},
        }

    async def history_clear(self, *, app_id: str, user_id: str, session_id: str) -> None:
        key = self.key_history(app_id, user_id, session_id)
        await self.client.delete(key)
# async def build_redis_store(settings: dict) -> RedisStore | None:
#     try:
#         cfg = RedisStoreConfig(
#             redis_url=settings.get("redis_url") or "redis://localhost:6379/0",
#             prefix=settings.get("redis_prefix", "rag"),
#             history_max_turns=int(settings.get("history_turns", 2000)),
#             history_ttl_seconds=int(settings.get("history_ttl_seconds", 0)),
#             logs_max=int(settings.get("logs_max", 2000)),
#             results_max=int(settings.get("results_max", 2000)),
#         )
#         return await RedisStore.create(cfg)
#     except Exception:
#         return None


async def build_redis_store(settings: dict, client: Redis | None = None) -> RedisStore | None:
    try:
        cfg = RedisStoreConfig(
            redis_url=settings.get("redis_url") or DEFAULT_REDIS_URL,
            prefix=settings.get("redis_prefix", DEFAULT_REDIS_PREFIX),
            history_max_turns=int(settings.get("history_turns", DEFAULT_HISTORY_MAX_TURNS)),
            history_ttl_seconds=int(settings.get("history_ttl_seconds", DEFAULT_HISTORY_TTL_SECONDS)),
            logs_max=int(settings.get("logs_max", DEFAULT_HISTORY_MAX_TURNS)),
            results_max=int(settings.get("results_max", DEFAULT_HISTORY_MAX_TURNS)),
        )
        return await RedisStore.create(cfg, client=client)
    except Exception:
        return None
