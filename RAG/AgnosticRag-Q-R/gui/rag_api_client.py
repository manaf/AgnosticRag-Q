from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, Iterator, Optional, Tuple

import requests


@dataclass
class RAGApiClient:
    """Synchronous HTTP client for the RAG API (FastAPI).

    The GUI is Tkinter-based (sync), so we keep this sync and call it from worker threads.
    """

    base_url: str = "http://127.0.0.1:8000"
    timeout_seconds: int = 30 #2000 # seconds # timeout=(3, 300) For long queries only:

    def _url(self, path: str) -> str:
        path = path if path.startswith("/") else f"/{path}"
        return self.base_url.rstrip("/") + path

    def _request(self, method: str, path: str, *, params: Optional[Dict[str, Any]] = None, json: Any = None, timeout: Optional[Any] = None) -> Any:
        resp = requests.request(
            method,
            self._url(path),
            params=params,
            json=json,
            timeout=timeout if timeout is not None else (3, self.timeout_seconds),
        )
        # Raise with a useful message
        if resp.status_code >= 400:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text
            raise RuntimeError(f"HTTP {resp.status_code} {method} {path}: {detail}")
        # try json
        ct = (resp.headers.get("content-type") or "").lower()
        if "application/json" in ct:
            return resp.json()
        return resp.text

    # -------- core endpoints --------
    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def get_settings(self) -> Dict[str, Any]:
        return self._request("GET", "/settings")

    def update_settings(self, settings_patch: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/settings", json=settings_patch)

    def reset_settings(self) -> Dict[str, Any]:
        return self._request("POST", "/settings/reset")

    def ping_qdrant(self) -> Dict[str, Any]:
        return self._request("GET", "/ping/qdrant")

    def qdrantWithInfo(self) -> Dict[str, Any]:
        return self._request("GET", "/ping/qdrantWithInfo", 
                             # long timeout for this endpoint which does more extensive checks and returns collection info : 
                             # for collection that support multi-vector (e.g. ColQwen), 
                             # it can take time to fetch the collection schema and stats
                             timeout=(3, max(self.timeout_seconds, 3600))) # 3600 seconds = 1 hour, to be safe for very large collections with many vectors and/or slow Qdrant instances. Adjust as needed.
    
    def list_collections(self) -> Dict[str, Any]:
        return self._request("GET", "/qdrant/collections")

    def latest_collection(self) -> Dict[str, Any]:
        return self._request("GET", "/qdrant/collections/latest")

    def build_index(self, *, docs_dir: Optional[str] = None, 
                    batch_size: Optional[int] = None,
                    txt_chunk_chars: Optional[int] = None, 
                    txt_overlap: Optional[int] = None,
                    group_lines: Optional[int] = None,
                    is_paragraph_enable: Optional[bool] = None,
                    include_marker_var: Optional[bool] = None,
                    marker_contains_var: Optional[bool] = None,
                    paragraph_end_str_var: Optional[str] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if docs_dir is not None:
            payload["docs_dir"] = docs_dir
        if batch_size is not None:
            payload["batch_size"] = batch_size
        if txt_chunk_chars is not None:
            payload["txt_chunk_chars"] = txt_chunk_chars
        if txt_overlap is not None:
            payload["txt_overlap"] = txt_overlap
        if group_lines is not None:
            payload["group_lines"] = group_lines
        if is_paragraph_enable is not None:
            payload["is_paragraph_enable"] = is_paragraph_enable
        if include_marker_var is not None:
            payload["include_marker_var"] = include_marker_var
        if marker_contains_var is not None:
            payload["marker_contains_var"] = marker_contains_var
        if paragraph_end_str_var is not None:
            payload["paragraph_end_str_var"] = paragraph_end_str_var
                                   
        return self._request("POST", "/index/build", json=payload or None, 
                             # long timeout for this endpoint which does more extensive checks and returns collection info : 
                             # for collection that support multi-vector (e.g. ColQwen), 
                             # it can take time to fetch the collection schema and stats
                             timeout=(3, max(self.timeout_seconds, 3600))) # 3600 seconds = 1 hour, to be safe for very large collections with many vectors and/or slow Qdrant instances. Adjust as needed.

    def query(self, *, query: str, topk_retrieve: Optional[int] = None, topk_use: Optional[int] = None,
              enable_rerank: Optional[bool] = None, 
              app_id: Optional[str] = None,
              session_id: Optional[str] = None, 
              user_id: Optional[str] = None,
              history_turns: Optional[int] = None, 
              history_max_turns: Optional[int] = None,
              history_ttl_seconds: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"query": query}
        for k, v in {
            "topk_retrieve": topk_retrieve,
            "topk_use": topk_use,
            "enable_rerank": enable_rerank,
            "app_id": app_id,
            "session_id": session_id,
            "user_id": user_id,
            "history_turns": history_turns,
            "history_max_turns": history_max_turns,
            "history_ttl_seconds": history_ttl_seconds,
        }.items():
            if v is not None:
                payload[k] = v
        return self._request("POST", "/query", json=payload, 
                             # long timeout for this endpoint which does more extensive checks and returns collection info : 
                             # for collection that support multi-vector (e.g. ColQwen), 
                             # it can take time to fetch the collection schema and stats
                             timeout=(3, max(self.timeout_seconds, 3600))) # 3600 seconds = 1 hour, to be safe for very large collections with many vectors and/or slow Qdrant instances. Adjust as needed.

    def query_stream(
        self,
        *,
        query: str,
        topk_retrieve: Optional[int] = None,
        topk_use: Optional[int] = None,
        enable_rerank: Optional[bool] = None,
        app_id: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        history_turns: Optional[int] = None,
        history_max_turns: Optional[int] = None,
        history_ttl_seconds: Optional[int] = None,
    ) -> Iterator[Tuple[str, Any]]:
        """
        Streaming call to /query_stream using SSE.
        Yields tuples: (event_name, data)
        - ("token", {"t": "..."})
        - ("done",  payload_dict)
        """
        payload: Dict[str, Any] = {"query": query}
        for k, v in {
            "topk_retrieve": topk_retrieve,
            "topk_use": topk_use,
            "enable_rerank": enable_rerank,
            "app_id": app_id,
            "session_id": session_id,
            "user_id": user_id,
            "history_turns": history_turns,
            "history_max_turns": history_max_turns,
            "history_ttl_seconds": history_ttl_seconds,
        }.items():
            if v is not None:
                payload[k] = v

        url = self._url("/query_stream")

        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=(3, max(self.timeout_seconds, 3600)), #timeout=(3, self.timeout_seconds),
            headers={"Accept": "text/event-stream"},
        ) as resp:
            if resp.status_code >= 400:
                try:
                    detail = resp.json()
                except Exception:
                    detail = resp.text
                raise RuntimeError(f"HTTP {resp.status_code} POST /query_stream: {detail}")

            current_event = None
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue

                line = raw.strip()

                if line.startswith("event:"):
                    current_event = line[len("event:") :].strip()
                    continue

                if line.startswith("data:"):
                    data_str = line[len("data:") :].strip()
                    try:
                        data = json.loads(data_str)
                    except Exception:
                        data = data_str

                    ev = current_event or "message"
                    yield (ev, data)
                    current_event = None

    # -------- optional: GUI tabs --------
    def get_logs(self, *, limit: int = 200, offset: int = 0) -> Any:
        return self._request("GET", "/logs", params={"limit": limit, "offset": offset})

    def clear_logs(self) -> Any:
        return self._request("DELETE", "/logs")

    def get_results(self, *, limit: int = 100, offset: int = 0) -> Any:
        return self._request("GET", "/results", params={"limit": limit, "offset": offset})

    def clear_results(self) -> Any:
        return self._request("DELETE", "/results")

    def history_last(self, *, app_id: str, user_id: str, session_id: str, n: int = 5) -> Any:
        return self._request(
            "GET",
            "/history/last",
            params={"app_id": app_id, "user_id": user_id, "session_id": session_id, "n": n},
        )

    def history_clear(self, *, app_id: str, user_id: str, session_id: str) -> Any:
        return self._request(
            "POST",
            "/history/clear",
            params={"app_id": app_id, "user_id": user_id, "session_id": session_id},
        )

    def history_get(self, *, app_id: str, user_id: str, session_id: str, limit: int = 500, offset: int = 0, newest_first: bool = False) -> Any:
        return self._request("GET", "/history", params={
            "app_id": app_id, "user_id": user_id, "session_id": session_id,
            "limit": limit, "offset": offset, "newest_first": newest_first
        })