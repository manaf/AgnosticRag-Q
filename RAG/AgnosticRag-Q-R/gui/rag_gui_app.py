from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import queue
import threading
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

sys.path.insert(0, str(Path(__file__).parent.parent))
from default_config import (
    ALL_PROVIDERS,
    DEFAULT_ANSWER_PROMPT_TEMPLATE,
    DEFAULT_APP_ID,
    DEFAULT_BATCH_SIZE,
    DEFAULT_COLLECTION_PREFIX,
    DEFAULT_DOCS_DIR,
    DEFAULT_ENABLE_AUTO_TRANSLATE,
    DEFAULT_ENABLE_REWRITE,
    DEFAULT_ENABLE_RERANK,
    DEFAULT_ENV_PATH,
    DEFAULT_HISTORY_MAX_TURNS,
    DEFAULT_HISTORY_REWRITE_TURNS,
    DEFAULT_HISTORY_TTL_SECONDS,
    DEFAULT_HISTORY_TURNS,
    DEFAULT_INCLUDE_MARKER,
    DEFAULT_IS_PARAGRAPH_ENABLE,
    DEFAULT_MARKER_CONTAINS,
    DEFAULT_PARAGRAPH_END_STR,
    DEFAULT_PROVIDER,
    # DEFAULT_QDRANT_API_KEY,
    DEFAULT_QDRANT_URL,
    DEFAULT_API_BASE_URL,
    DEFAULT_REDIS_PREFIX,
    DEFAULT_REDIS_STORE,
    DEFAULT_REDIS_URL,
    DEFAULT_RERANK_PROMPT_TEMPLATE,
    DEFAULT_SESSION_ID,
    DEFAULT_TEXT_GROUP_LINES,
    DEFAULT_TOPK_RETRIEVE,
    DEFAULT_TOPK_USE,
    DEFAULT_TRANSLATE_PROMPT_TEMPLATE,
    DEFAULT_REWRITE_PROMPT_TEMPLATE,
    DEFAULT_TXT_CHUNK_CHARS,
    DEFAULT_TXT_OVERLAP,
    DEFAULT_USER_ID,
    GEMINI_PROVIDER,
    OLLAMA_PROVIDER,
    OPENAI_PROVIDER,
    # RAG_DATA_0_FOLDER_NAME,
    # RAG_DATA_1_FOLDER_NAME,
    # RAG_DATA_2_FOLDER_NAME,
    SETTINGS_FILE_NAME,
    default_settings,
)
from models_config import CHAT_MODELS, CHAT_MODELS_GEMINI, CHAT_MODELS_OPENAI, DEFAULT_MODEL, EMBEDDING_MODEL, EMBEDDING_MODELS, EMBEDDING_MODELS_GEMINI, EMBEDDING_MODELS_OPENAI
from rag_api_client import RAGApiClient
from redis_store_gui import RedisStore, RedisStoreConfig

from rag_settings import (
    # ALL_PROVIDERS,
    APP_TITLE,
    load_env,
    load_settings,
    safe_bool,
    safe_int,
    save_settings,
    # DEFAULT_ANSWER_PROMPT_TEMPLATE,
    # DEFAULT_APP_ID,
    # DEFAULT_COLLECTION_PREFIX,
    # DEFAULT_DOCS_DIR,
    # DEFAULT_ENABLE_RERANK,
    # DEFAULT_ENV_PATH,
    # DEFAULT_HISTORY_TURNS,
    # DEFAULT_PROVIDER,
    # DEFAULT_QDRANT_API_KEY,
    # DEFAULT_QDRANT_URL,
    # DEFAULT_API_BASE_URL,
    # DEFAULT_REDIS_URL,
    # DEFAULT_RERANK_PROMPT_TEMPLATE,
    # DEFAULT_SESSION_ID,
    # DEFAULT_TEXT_GROUP_LINES,
    # DEFAULT_TOPK_RETRIEVE,
    # DEFAULT_TOPK_USE,
    # DEFAULT_TRANSLATE_PROMPT_TEMPLATE,
    # DEFAULT_USER_ID,
    # GEMINI_PROVIDER,
    # OLLAMA_PROVIDER,
    # OPENAI_PROVIDER,
    # RAG_DATA_0_FOLDER_NAME,
    # RAG_DATA_1_FOLDER_NAME,
    # RAG_DATA_2_FOLDER_NAME,
    # SETTINGS_FILE_NAME,
    # detect_provider_for_model,
    # load_env,
    # load_settings,
    # default_settings,
    # resolve_docs_dir,
    # safe_bool,
    # safe_int,
    # save_settings,
    # CHAT_MODELS,
    # DEFAULT_MODEL,
    # EMBEDDING_MODEL,
    # EMBEDDING_MODELS,
    # EMBEDDING_MODELS_GEMINI,
    # EMBEDDING_MODELS_OPENAI,
    # CHAT_MODELS_GEMINI,
    # CHAT_MODELS_OPENAI,
)


class RAGAppGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1100x760")

        # confirm export on close
        # self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Paths
        self.settings_path = Path(__file__).resolve().parent / SETTINGS_FILE_NAME
        self.script_dir = Path(__file__).resolve().parent.parent
        # self.base_dir = self.script_dir / RAG_DATA_0_FOLDER_NAME
        # self.csv_dir = DEFAULT_DOCS_DIR #self.base_dir / RAG_DATA_1_FOLDER_NAME / RAG_DATA_2_FOLDER_NAME
        # self.csv_dir.mkdir(parents=True, exist_ok=True)
        # print(f"Data folder: {self.csv_dir}")

        # --------- LOAD SETTINGS (or defaults) BEFORE creating tk variables ----------
        loaded = self._load_settings_file()
        self._set_vars_from_data(loaded=loaded)
        '''
        # docs folder path from settings
        self.docs_dir_var = tk.StringVar(value=loaded.get("docs_dir", DEFAULT_DOCS_DIR))
        self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        print(f"Data folder: {self.csv_dir}")

        # prompt templates from settings
        self.rerank_prompt_var = tk.StringVar(value=loaded.get("rerank_prompt_template", DEFAULT_RERANK_PROMPT_TEMPLATE))
        self.answer_prompt_var = tk.StringVar(value=loaded.get("answer_prompt_template", DEFAULT_ANSWER_PROMPT_TEMPLATE))
        self.translate_prompt_var = tk.StringVar(value=loaded.get("translate_prompt_template", DEFAULT_TRANSLATE_PROMPT_TEMPLATE))
        self.enable_auto_translate_var = tk.StringVar(value=loaded.get("enable_auto_translate", DEFAULT_ENABLE_AUTO_TRANSLATE))
        
        self.main_provider_var = tk.StringVar(value=loaded.get("main_provider", DEFAULT_PROVIDER))
        self.embedding_provider_var = tk.StringVar(value=loaded.get("embedding_provider", DEFAULT_PROVIDER))
        self.translate_provider_var = tk.StringVar(value=loaded.get("translate_provider", DEFAULT_PROVIDER))
        self.env_path_var = tk.StringVar(value=loaded.get("env_path", DEFAULT_ENV_PATH))

        # RAG API base URL (the GUI calls the API; the API owns the engine + Redis)
        self.api_base_url_var = tk.StringVar(value=loaded.get("api_base_url", DEFAULT_API_BASE_URL))

        # Redis settings
        self.redis_url_var = tk.StringVar(value=loaded.get("redis_url", DEFAULT_REDIS_URL))
        self.app_id_var = tk.StringVar(value=loaded.get("app_id", DEFAULT_APP_ID))
        self.session_id_var = tk.StringVar(value=loaded.get("session_id", DEFAULT_SESSION_ID))
        self.user_id_var = tk.StringVar(value=loaded.get("user_id", DEFAULT_USER_ID))
        self.history_turns_var = tk.IntVar(value=safe_int(loaded.get("history_turns", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS))

        # self._load_env_from_settings()

        # # Models state
        # self.embedding_model = EMBEDDING_MODEL
        # self.main_model = DEFAULT_MODEL

        # Models state (load from file if exists)
        self.embedding_model = loaded.get("embedding_model", EMBEDDING_MODEL)  
        self.main_model = loaded.get("main_model", DEFAULT_MODEL)          
        self.translate_model = loaded.get("translate_model", DEFAULT_MODEL)

        # # Settings state
        # self.qdrant_url = tk.StringVar(value=DEFAULT_QDRANT_URL)
        # self.collection_prefix = tk.StringVar(value=DEFAULT_COLLECTION_PREFIX)
        # self.topk_retrieve = tk.IntVar(value=DEFAULT_TOPK_RETRIEVE)
        # self.topk_use = tk.IntVar(value=DEFAULT_TOPK_USE)
        # self.enable_rerank = tk.BooleanVar(value=DEFAULT_ENABLE_RERANK)
        # self.text_group_lines = tk.IntVar(value=DEFAULT_TEXT_GROUP_LINES)

        # Settings state (load from file if exists)
        self.qdrant_url = tk.StringVar(value=loaded.get("qdrant_url", DEFAULT_QDRANT_URL))
        self.collection_prefix = tk.StringVar(value=loaded.get("collection_prefix", DEFAULT_COLLECTION_PREFIX))
        self.topk_retrieve = tk.IntVar(value=safe_int(loaded.get("topk_retrieve", DEFAULT_TOPK_RETRIEVE), DEFAULT_TOPK_RETRIEVE))
        self.topk_use = tk.IntVar(value=safe_int(loaded.get("topk_use", DEFAULT_TOPK_USE), DEFAULT_TOPK_USE))
        self.enable_rerank = tk.BooleanVar(value=safe_bool(loaded.get("enable_rerank", DEFAULT_ENABLE_RERANK), DEFAULT_ENABLE_RERANK))
        self.text_group_lines = tk.IntVar(value=safe_int(loaded.get("text_group_lines", DEFAULT_TEXT_GROUP_LINES), DEFAULT_TEXT_GROUP_LINES))

        # self.history_turns = tk.IntVar(value=safe_int(loaded.get("history_turns", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS))
        '''
        # # Engine (created lazily/refreshable)
        # self.engine = self._make_engine()

        # Thread-safe UI logging via queue
        self.ui_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()

        # Build UI
        self._build_ui() # here init logging

        self._load_env_from_settings() # load env after UI is built, for logging

        # API client (sync). Calls should run in worker threads.
        self.api = RAGApiClient(base_url=self.api_base_url_var.get())

        # Ensure combos reflect loaded models (and clamp if invalid)
        if self.embedding_model not in EMBEDDING_MODELS:
            self.embedding_model = EMBEDDING_MODEL
        if self.main_model not in CHAT_MODELS:
            self.main_model = DEFAULT_MODEL
        self.embedding_combo.set(self.embedding_model)
        self.main_combo.set(self.main_model)
        # (Engine runs in the API)
        # self._init_redis_store()
        self._init_redis_store_async()
        
        # Start UI queue pump
        self._pump_ui_queue()

    # def _set_vars_from_data1(self, loaded: Dict[str, Any]):
    #     # docs folder path from settings
    #     self.docs_dir_var = tk.StringVar(value=loaded.get("docs_dir", DEFAULT_DOCS_DIR))
    #     self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
    #     self.csv_dir.mkdir(parents=True, exist_ok=True)
    #     print(f"Data folder: {self.csv_dir}")

    #     # prompt templates from settings
    #     self.rerank_prompt_var = tk.StringVar(value=loaded.get("rerank_prompt_template", DEFAULT_RERANK_PROMPT_TEMPLATE))
    #     self.answer_prompt_var = tk.StringVar(value=loaded.get("answer_prompt_template", DEFAULT_ANSWER_PROMPT_TEMPLATE))
    #     self.translate_prompt_var = tk.StringVar(value=loaded.get("translate_prompt_template", DEFAULT_TRANSLATE_PROMPT_TEMPLATE))
    #     self.enable_auto_translate_var = tk.BooleanVar(value=safe_bool(loaded.get("enable_auto_translate", DEFAULT_ENABLE_AUTO_TRANSLATE), DEFAULT_ENABLE_AUTO_TRANSLATE))
        
    #     self.main_provider_var = tk.StringVar(value=loaded.get("main_provider", DEFAULT_PROVIDER))
    #     self.embedding_provider_var = tk.StringVar(value=loaded.get("embedding_provider", DEFAULT_PROVIDER))
    #     self.translate_provider_var = tk.StringVar(value=loaded.get("translate_provider", DEFAULT_PROVIDER))

    #     # self.main_provider_var = loaded.get("main_provider", DEFAULT_PROVIDER)
    #     # self.embedding_provider_var = loaded.get("embedding_provider", DEFAULT_PROVIDER)
    #     # self.translate_provider_var = loaded.get("translate_provider", DEFAULT_PROVIDER)

    #     self.env_path_var = tk.StringVar(value=loaded.get("env_path", DEFAULT_ENV_PATH))

    #     # RAG API base URL (the GUI calls the API; the API owns the engine + Redis)
    #     self.api_base_url_var = tk.StringVar(value=loaded.get("api_base_url", DEFAULT_API_BASE_URL))

    #     # Redis settings
    #     self.redis_url_var = tk.StringVar(value=loaded.get("redis_url", DEFAULT_REDIS_URL))
    #     self.app_id_var = tk.StringVar(value=loaded.get("app_id", DEFAULT_APP_ID))
    #     self.session_id_var = tk.StringVar(value=loaded.get("session_id", DEFAULT_SESSION_ID))
    #     self.user_id_var = tk.StringVar(value=loaded.get("user_id", DEFAULT_USER_ID))
    #     # self.history_turns_var = tk.IntVar(value=safe_int(loaded.get("history_turns", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS))
    #     self.redis_prefix_var = tk.StringVar(value=loaded.get("redis_prefix", DEFAULT_REDIS_PREFIX))
    #     self.redis_store_key_var = tk.StringVar(value=loaded.get("redis_store", DEFAULT_REDIS_STORE))
    #     # self._load_env_from_settings()

    #     # # Models state
    #     # self.embedding_model = EMBEDDING_MODEL
    #     # self.main_model = DEFAULT_MODEL

    #     # Models state (load from file if exists)
    #     self.embedding_model = loaded.get("embedding_model", EMBEDDING_MODEL)  
    #     self.main_model = loaded.get("main_model", DEFAULT_MODEL)          
    #     self.translate_model = loaded.get("translate_model", DEFAULT_MODEL)

    #     # # Settings state
    #     # self.qdrant_url = tk.StringVar(value=DEFAULT_QDRANT_URL)
    #     # self.collection_prefix = tk.StringVar(value=DEFAULT_COLLECTION_PREFIX)
    #     # self.topk_retrieve = tk.IntVar(value=DEFAULT_TOPK_RETRIEVE)
    #     # self.topk_use = tk.IntVar(value=DEFAULT_TOPK_USE)
    #     # self.enable_rerank = tk.BooleanVar(value=DEFAULT_ENABLE_RERANK)
    #     # self.text_group_lines = tk.IntVar(value=DEFAULT_TEXT_GROUP_LINES)

    #     # Settings state (load from file if exists)
    #     self.qdrant_url = tk.StringVar(value=loaded.get("qdrant_url", DEFAULT_QDRANT_URL))
    #     self.collection_prefix = tk.StringVar(value=loaded.get("collection_prefix", DEFAULT_COLLECTION_PREFIX))
    #     self.topk_retrieve = tk.IntVar(value=safe_int(loaded.get("topk_retrieve", DEFAULT_TOPK_RETRIEVE), DEFAULT_TOPK_RETRIEVE))
    #     self.topk_use = tk.IntVar(value=safe_int(loaded.get("topk_use", DEFAULT_TOPK_USE), DEFAULT_TOPK_USE))
    #     self.enable_rerank = tk.BooleanVar(value=safe_bool(loaded.get("enable_rerank", DEFAULT_ENABLE_RERANK), DEFAULT_ENABLE_RERANK))
    #     # self.text_group_lines = tk.IntVar(value=safe_int(loaded.get("text_group_lines", DEFAULT_TEXT_GROUP_LINES), DEFAULT_TEXT_GROUP_LINES))

    #     # Chunking: paragraph mode
    #     self.is_paragraph_enable = tk.BooleanVar(value=safe_bool(loaded.get("is_paragraph_enable", DEFAULT_IS_PARAGRAPH_ENABLE), DEFAULT_IS_PARAGRAPH_ENABLE))
    #     self.paragraph_end_str_var = tk.StringVar(value=loaded.get("paragraph_end_str", DEFAULT_PARAGRAPH_END_STR))
    #     self.include_marker_var = tk.BooleanVar(value=safe_bool(loaded.get("include_marker", DEFAULT_INCLUDE_MARKER), DEFAULT_INCLUDE_MARKER))
    #     self.marker_contains_var = tk.BooleanVar(value=safe_bool(loaded.get("marker_contains", DEFAULT_MARKER_CONTAINS), DEFAULT_MARKER_CONTAINS))

    #     self.text_group_lines_var = tk.IntVar(value=safe_int(loaded.get("text_group_lines", DEFAULT_TEXT_GROUP_LINES), DEFAULT_TEXT_GROUP_LINES))
    #     self.txt_chunk_chars_var = tk.IntVar(value=safe_int(loaded.get("txt_chunk_chars", DEFAULT_TXT_CHUNK_CHARS), DEFAULT_TXT_CHUNK_CHARS))
    #     self.txt_overlap_var = tk.IntVar(value=safe_int(loaded.get("txt_overlap", DEFAULT_TXT_OVERLAP), DEFAULT_TXT_OVERLAP))
    #     self.batch_size_var = tk.IntVar(value=safe_int(loaded.get("batch_size", DEFAULT_BATCH_SIZE), DEFAULT_BATCH_SIZE))

    #     self.history_turns_var = tk.IntVar(value=safe_int(loaded.get("history_turns", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS))
    #     self.history_max_turns_var = tk.IntVar(value=safe_int(loaded.get("history_max_turns", DEFAULT_HISTORY_MAX_TURNS), DEFAULT_HISTORY_MAX_TURNS))
    #     self.history_ttl_seconds_var = tk.IntVar(value=safe_int(loaded.get("history_ttl_seconds", DEFAULT_HISTORY_TTL_SECONDS), DEFAULT_HISTORY_TTL_SECONDS))

    #     # self.history_turns = tk.IntVar(value=safe_int(loaded.get("history_turns", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS))

    #     # Reflect in UI combos if built
    #     if hasattr(self, "embedding_combo"):
    #         self.embedding_combo.set(self.embedding_model)
    #     if hasattr(self, "main_combo"):
    #         self.main_combo.set(self.main_model)
    #     if hasattr(self, "translate_combo"):
    #         self.translate_combo.set(self.translate_model)

    #     # Reflect in text widgets if built
    #     if hasattr(self, "rerank_prompt_text"):
    #         self.rerank_prompt_text.delete("1.0", tk.END)
    #         self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())
    #     if hasattr(self, "answer_prompt_text"):
    #         self.answer_prompt_text.delete("1.0", tk.END)
    #         self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())
    #     if hasattr(self, "translate_prompt_text"):
    #         self.translate_prompt_text.delete("1.0", tk.END)
    #         self.translate_prompt_text.insert("1.0", self.translate_prompt_var.get())

    # def _set_or_create_var1(self, name: str, var_type, value):
    #     """
    #     If var exists -> set()
    #     Else -> create it.
    #     """
    #     if hasattr(self, name) and getattr(self, name) is not None:
    #         try:
    #             getattr(self, name).set(value)
    #             return
    #         except Exception:
    #             pass
    #     setattr(self, name, var_type(value))

    def _set_or_create_var(self, name: str, var_cls, value):
        """
        If the tk variable already exists -> set(value)
        Else -> create it with master + value.
        """
        if hasattr(self, name) and getattr(self, name) is not None:
            try:
                getattr(self, name).set(value)
                return
            except Exception:
                pass

        # IMPORTANT: use keyword 'value', and pass master
        setattr(self, name, var_cls(master=self.root, value=value))

    def _set_vars_from_data(self, loaded: Dict[str, Any]):
        # docs folder
        self._set_or_create_var("docs_dir_var", tk.StringVar, loaded.get("docs_dir", DEFAULT_DOCS_DIR))
        self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
        self.csv_dir.mkdir(parents=True, exist_ok=True)

        # templates
        self._set_or_create_var("rerank_prompt_var", tk.StringVar, loaded.get("rerank_prompt_template", DEFAULT_RERANK_PROMPT_TEMPLATE))
        self._set_or_create_var("answer_prompt_var", tk.StringVar, loaded.get("answer_prompt_template", DEFAULT_ANSWER_PROMPT_TEMPLATE))
        self._set_or_create_var("translate_prompt_var", tk.StringVar, loaded.get("translate_prompt_template", DEFAULT_TRANSLATE_PROMPT_TEMPLATE))
        self._set_or_create_var("rewrite_prompt_var", tk.StringVar, loaded.get("rewrite_prompt_template", DEFAULT_REWRITE_PROMPT_TEMPLATE))
        self._set_or_create_var("enable_auto_translate_var", tk.BooleanVar, safe_bool(loaded.get("enable_auto_translate", DEFAULT_ENABLE_AUTO_TRANSLATE), DEFAULT_ENABLE_AUTO_TRANSLATE))
        self._set_or_create_var("enable_rewrite_var", tk.BooleanVar, safe_bool(loaded.get("enable_rewrite", DEFAULT_ENABLE_REWRITE), DEFAULT_ENABLE_REWRITE))

        # providers + env + base url
        self._set_or_create_var("main_provider_var", tk.StringVar, loaded.get("main_provider", DEFAULT_PROVIDER))
        self._set_or_create_var("embedding_provider_var", tk.StringVar, loaded.get("embedding_provider", DEFAULT_PROVIDER))
        self._set_or_create_var("translate_provider_var", tk.StringVar, loaded.get("translate_provider", DEFAULT_PROVIDER))
        self._set_or_create_var("rewrite_provider_var", tk.StringVar, loaded.get("rewrite_provider", DEFAULT_PROVIDER))
        self._set_or_create_var("env_path_var", tk.StringVar, loaded.get("env_path", DEFAULT_ENV_PATH))
        self._set_or_create_var("api_base_url_var", tk.StringVar, loaded.get("api_base_url", DEFAULT_API_BASE_URL))

        # redis
        self._set_or_create_var("redis_url_var", tk.StringVar, loaded.get("redis_url", DEFAULT_REDIS_URL))
        self._set_or_create_var("redis_prefix_var", tk.StringVar, loaded.get("redis_prefix", DEFAULT_REDIS_PREFIX))
        self._set_or_create_var("redis_store_key_var", tk.StringVar, loaded.get("redis_store", DEFAULT_REDIS_STORE))

        # ids
        self._set_or_create_var("app_id_var", tk.StringVar, loaded.get("app_id", DEFAULT_APP_ID))
        self._set_or_create_var("session_id_var", tk.StringVar, loaded.get("session_id", DEFAULT_SESSION_ID))
        self._set_or_create_var("user_id_var", tk.StringVar, loaded.get("user_id", DEFAULT_USER_ID))

        # settings
        self._set_or_create_var("qdrant_url", tk.StringVar, loaded.get("qdrant_url", DEFAULT_QDRANT_URL))
        self._set_or_create_var("collection_prefix", tk.StringVar, loaded.get("collection_prefix", DEFAULT_COLLECTION_PREFIX))
        self._set_or_create_var("topk_retrieve", tk.IntVar, safe_int(loaded.get("topk_retrieve", DEFAULT_TOPK_RETRIEVE), DEFAULT_TOPK_RETRIEVE))
        self._set_or_create_var("topk_use", tk.IntVar, safe_int(loaded.get("topk_use", DEFAULT_TOPK_USE), DEFAULT_TOPK_USE))
        self._set_or_create_var("enable_rerank", tk.BooleanVar, safe_bool(loaded.get("enable_rerank", DEFAULT_ENABLE_RERANK), DEFAULT_ENABLE_RERANK))

        # chunking
        self._set_or_create_var("text_group_lines_var", tk.IntVar, safe_int(loaded.get("text_group_lines", DEFAULT_TEXT_GROUP_LINES), DEFAULT_TEXT_GROUP_LINES))
        self._set_or_create_var("txt_chunk_chars_var", tk.IntVar, safe_int(loaded.get("txt_chunk_chars", DEFAULT_TXT_CHUNK_CHARS), DEFAULT_TXT_CHUNK_CHARS))
        self._set_or_create_var("txt_overlap_var", tk.IntVar, safe_int(loaded.get("txt_overlap", DEFAULT_TXT_OVERLAP), DEFAULT_TXT_OVERLAP))
        self._set_or_create_var("batch_size_var", tk.IntVar, safe_int(loaded.get("batch_size", DEFAULT_BATCH_SIZE), DEFAULT_BATCH_SIZE))

        # Structured CSV lookup
        self._set_or_create_var("enable_structured_csv_lookup_var", tk.BooleanVar, safe_bool(loaded.get("enable_structured_csv_lookup", True), True),)
        self._set_or_create_var("enable_exact_filter_first_var", tk.BooleanVar, safe_bool(loaded.get("enable_exact_filter_first", False), False),)
        self._set_or_create_var("enable_qdrant_hybrid_search_csv_var", tk.BooleanVar, safe_bool(loaded.get("enable_qdrant_hybrid_search_csv", False), False),)

        # Chunking: paragraph mode
        self._set_or_create_var("is_paragraph_enable", tk.BooleanVar, safe_bool(loaded.get("is_paragraph_enable", DEFAULT_IS_PARAGRAPH_ENABLE), DEFAULT_IS_PARAGRAPH_ENABLE))
        self._set_or_create_var("paragraph_end_str_var", tk.StringVar, loaded.get("paragraph_end_str", DEFAULT_PARAGRAPH_END_STR))
        self._set_or_create_var("include_marker_var", tk.BooleanVar, safe_bool(loaded.get("include_marker", DEFAULT_INCLUDE_MARKER), DEFAULT_INCLUDE_MARKER))
        self._set_or_create_var("marker_contains_var", tk.BooleanVar, safe_bool(loaded.get("marker_contains", DEFAULT_MARKER_CONTAINS), DEFAULT_MARKER_CONTAINS))

        # history
        self._set_or_create_var("history_turns_var", tk.IntVar, safe_int(loaded.get("history_turns", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS))
        self._set_or_create_var("history_rewrite_turns_var", tk.IntVar, safe_int(loaded.get("history_rewrite_turns", DEFAULT_HISTORY_REWRITE_TURNS), DEFAULT_HISTORY_REWRITE_TURNS))
        self._set_or_create_var("history_max_turns_var", tk.IntVar, safe_int(loaded.get("history_max_turns", DEFAULT_HISTORY_MAX_TURNS), DEFAULT_HISTORY_MAX_TURNS))
        self._set_or_create_var("history_ttl_seconds_var", tk.IntVar, safe_int(loaded.get("history_ttl_seconds", DEFAULT_HISTORY_TTL_SECONDS), DEFAULT_HISTORY_TTL_SECONDS))

        # models (not tk vars)
        self.embedding_model = loaded.get("embedding_model", EMBEDDING_MODEL)
        self.main_model = loaded.get("main_model", DEFAULT_MODEL)
        self.translate_model = loaded.get("translate_model", DEFAULT_MODEL)
        self.rewrite_model = loaded.get("rewrite_model", DEFAULT_MODEL)

        # reflect in combos if built
        if hasattr(self, "embedding_combo"):
            self.embedding_combo.set(self.embedding_model)
        if hasattr(self, "main_combo"):
            self.main_combo.set(self.main_model)
        if hasattr(self, "translate_combo"):
            self.translate_combo.set(self.translate_model)

        if hasattr(self, "rewrite_combo"):
            self.rewrite_combo.set(self.rewrite_model)

        # reflect in text widgets if built
        if hasattr(self, "rerank_prompt_text"):
            self.rerank_prompt_text.delete("1.0", tk.END)
            self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())
        if hasattr(self, "answer_prompt_text"):
            self.answer_prompt_text.delete("1.0", tk.END)
            self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())
        if hasattr(self, "translate_prompt_text"):
            self.translate_prompt_text.delete("1.0", tk.END)
            self.translate_prompt_text.insert("1.0", self.translate_prompt_var.get())
        if hasattr(self, "rewrite_prompt_text"):
            self.rewrite_prompt_text.delete("1.0", tk.END)
            self.rewrite_prompt_text.insert("1.0", self.rewrite_prompt_var.get())

    def _load_env_from_settings(self):
        env_path = load_env(self.env_path_var.get(), script_dir=self.script_dir)
        if env_path is None:
            return
        if env_path.exists():
            self._append_log(f"[ENV] Loaded: {env_path}")
        else:
            self._append_log(f"[ENV] env_path Not found: {env_path}")

    # def _init_redis_store1(self):
    #     # keep last init error for UI
    #     self.redis_init_error = None

    #     try:
    #         cfg = RedisStoreConfig(
    #             redis_url=self.redis_url_var.get(),
    #             app_id=self.app_id_var.get(),
    #             # user_id=default_user_id(),
    #             user_id=self.user_id_var.get(),
    #             session_id=self.session_id_var.get(),
    #             history_max_turns=50,
    #         )

    #         self.redis_store = RedisStore(cfg)

    #         # RedisStore may be disabled if redis-py missing or url empty
    #         if not self.redis_store.enabled:
    #             self.redis_init_error = self.redis_store.last_error or "Redis disabled"
    #             self._append_log(f"[Redis] Disabled: {self.redis_init_error}")
    #             return

    #         # ping may fail if server not running yet
    #         if self.redis_store.ping():
    #             self._append_log(f"[Redis] Connected OK: {self.redis_url_var.get()}")
    #         else:
    #             self.redis_init_error = self.redis_store.last_error or "Ping failed"
    #             self._append_log(f"[Redis] Unreachable: {self.redis_init_error}")

    #     except Exception as e:
    #         self.redis_store = None
    #         self.redis_init_error = str(e)
    #         self._append_log(f"[Redis] Init error: {self.redis_init_error}")

    # def _init_redis_store_async1(self) -> None:
    #     def worker():
    #         try:
    #             # do the slow work here
    #             self.redis_init_error = None
    #             cfg = RedisStoreConfig(
    #                 redis_url=self.redis_url_var.get(),
    #                 app_id=self.app_id_var.get(),
    #                 user_id=self.user_id_var.get(),
    #                 session_id=self.session_id_var.get(),
    #                 history_max_turns=50,
    #             )
    #             rs = RedisStore(cfg)

    #             if not rs.enabled:
    #                 err = rs.last_error or "Redis disabled"
    #                 self.redis_store = rs
    #                 self.redis_init_error = err
    #                 self._append_log_threadsafe(f"[Redis] Disabled: {err}")
    #                 return

    #             ok = rs.ping()
    #             self.redis_store = rs
    #             if ok:
    #                 self._append_log_threadsafe(f"[Redis] Connected OK: {self.redis_url_var.get()}")
    #             else:
    #                 err = rs.last_error or "Ping failed"
    #                 self.redis_init_error = err
    #                 self._append_log_threadsafe(f"[Redis] Unreachable: {err}")

    #         except Exception as e:
    #             self.redis_store = None
    #             self.redis_init_error = str(e)
    #             self._append_log_threadsafe(f"[Redis] Init error: {self.redis_init_error}")

    #     threading.Thread(target=worker, daemon=True).start()

    def _make_redis_store_and_ping(self) -> tuple[RedisStore | None, str | None]:
        """
        Core Redis init logic (NO UI ops, NO logging).
        Returns: (redis_store_or_none, error_message_or_none)
        """
        try:
            cfg = RedisStoreConfig(
                redis_url=self.redis_url_var.get(),
                app_id=self.app_id_var.get(),
                user_id=self.user_id_var.get(),
                session_id=self.session_id_var.get(),
                history_max_turns=50,
            )
            rs = RedisStore(cfg)

            if not rs.enabled:
                return rs, (rs.last_error or "Redis disabled")

            if rs.ping():
                return rs, None

            return rs, (rs.last_error or "Ping failed")

        except Exception as e:
            return None, str(e)

    def _init_redis_store(self, is_threadsafe: bool = False) -> None:
        rs, err = self._make_redis_store_and_ping()
        self.redis_store = rs
        self.redis_init_error = err

        if rs is None:
            self._append_log(f"[Redis] Init error: {err}", is_threadsafe=is_threadsafe)
            return

        if err:
            if not rs.enabled:
                self._append_log(f"[Redis] Disabled: {err}", is_threadsafe=is_threadsafe)
            else:
                self._append_log(f"[Redis] Unreachable: {err}", is_threadsafe=is_threadsafe)
        else:
            self._append_log(f"[Redis] Connected OK: {self.redis_url_var.get()}", is_threadsafe=is_threadsafe)
    
    def _init_redis_store_async(self) -> None:
        def worker():
            # rs, err = self._make_redis_store_and_ping()
            # self.redis_store = rs
            # self.redis_init_error = err

            # if rs is None:
            #     self._append_log_threadsafe(f"[Redis] Init error: {err}")
            #     return

            # if err:
            #     if not rs.enabled:
            #         self._append_log_threadsafe(f"[Redis] Disabled: {err}")
            #     else:
            #         self._append_log_threadsafe(f"[Redis] Unreachable: {err}")
            # else:
            #     self._append_log_threadsafe(f"[Redis] Connected OK: {self.redis_url_var.get()}")

            self._init_redis_store()

        threading.Thread(target=worker, daemon=True).start()

    # (Engine runs in the API)

    def _open_docs_dir(self):
        path = self._resolve_docs_dir(self.docs_dir_var.get())
        try:
            path.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        if not path.exists():
            messagebox.showwarning("Warning", f"Folder does not exist:\n{path}")
            return

        try:
            # Windows
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
                return

            # macOS
            if sys.platform == "darwin":
                subprocess.run(["open", str(path)], check=False)
                return

            # Linux
            subprocess.run(["xdg-open", str(path)], check=False)

        except Exception as e:
            messagebox.showwarning("Warning", f"Failed to open folder:\n{path}\n\n{e}")

    def _browse_docs_dir(self):
        # start from current value if possible
        initial = str(self._resolve_docs_dir(self.docs_dir_var.get()))
        if not Path(initial).exists():
            initial = str(self.script_dir)

        selected = filedialog.askdirectory(
            title="Select Docs Folder (CSV/TXT for indexing)",
            initialdir=initial,
            mustexist=True,
        )
        if not selected:
            return

        # Prefer saving relative paths (cleaner + portable)
        try:
            rel = Path(selected).resolve().relative_to(self.script_dir.resolve())
            self.docs_dir_var.set(str(rel))
        except Exception:
            # fallback: store absolute
            self.docs_dir_var.set(str(Path(selected).resolve()))

        # Update live folder target
        self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
        self.csv_dir.mkdir(parents=True, exist_ok=True)

        self._append_log(f"[Settings] Docs folder set to: {self.csv_dir}")

    # def _resolve_docs_dir(self, p: str) -> Path:
    #     p = (p or "").strip()
    #     if not p:
    #         p = DEFAULT_DOCS_DIR
    #     path = Path(p)
    #     if not path.is_absolute():
    #         path = self.script_dir / path
    #     return path

    def _resolve_docs_dir(self, p: str) -> Path:
        p = (p or "").strip()

        if not p:
            return Path(DEFAULT_DOCS_DIR)

        path = Path(p)

        # If user provided absolute path → use it as-is
        if path.is_absolute(): # D:\LLM\LLMs_Tests\RAG\rag_data\my_csvs\docs
            return path

        # Otherwise treat it as relative to project root #rag_data\my_csvs\docs
        return (self.script_dir / path).resolve()

    # ---------- UI Layout ----------
    def _build_ui(self):
        # Top toolbar
        toolbar = tk.Frame(self.root)
        toolbar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=8)

        tk.Label(toolbar, text="Embedding Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.embedding_combo = ttk.Combobox(
            toolbar, values=EMBEDDING_MODELS, state="readonly", width=20
        )
        self.embedding_combo.set(self.embedding_model)
        self.embedding_combo.pack(side=tk.LEFT, padx=(0, 14))
        self.embedding_combo.bind("<<ComboboxSelected>>", self._on_embedding_changed)

        tk.Label(toolbar, text="Main Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.main_combo = ttk.Combobox(
            toolbar, values=CHAT_MODELS, state="readonly", width=20
        )
        self.main_combo.set(self.main_model)
        self.main_combo.pack(side=tk.LEFT, padx=(0, 14))
        self.main_combo.bind("<<ComboboxSelected>>", self._on_main_changed)

        tk.Label(toolbar, text="Translate Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.translate_combo = ttk.Combobox(
            toolbar, values=CHAT_MODELS, state="readonly", width=20
        )
        self.translate_combo.set(self.translate_model)
        self.translate_combo.pack(side=tk.LEFT, padx=(0, 14))
        self.translate_combo.bind("<<ComboboxSelected>>", self._on_translate_changed)

        tk.Label(toolbar, text="Rewrite Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.rewrite_combo = ttk.Combobox(
            toolbar, values=CHAT_MODELS, state="readonly", width=20
        )
        self.rewrite_combo.set(self.rewrite_model)
        self.rewrite_combo.pack(side=tk.LEFT, padx=(0, 0))
        self.rewrite_combo.bind("<<ComboboxSelected>>", self._on_rewrite_changed)

        ttk.Separator(self.root, orient="horizontal").pack(fill=tk.X, padx=8, pady=(0, 6))

        # Notebook tabs
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.tab_query = tk.Frame(self.nb)
        self.tab_results = tk.Frame(self.nb)
        self.tab_logs = tk.Frame(self.nb)
        self.tab_history = tk.Frame(self.nb)
        # self.tab_settings = tk.Frame(self.nb)
        self.tab_settings = tk.Frame(self.nb)

        self.nb.add(self.tab_query, text="Query")
        self.nb.add(self.tab_results, text="Results")
        self.nb.add(self.tab_logs, text="Logs")
        self.nb.add(self.tab_history, text="History")
        # self.nb.add(self.tab_settings, text="Settings")
        self.nb.add(self.tab_settings, text="Settings")

        self._build_tab_query()
        self._build_tab_results()
        self._build_tab_logs()  # Build the logs tab
        self._build_tab_history()
        # self._build_tab_settings()
        self._build_tab_settings()

    # def _enable_text_copy_paste(self, text_widget: tk.Text):
    #     # ----- Keyboard shortcuts -----
    #     text_widget.bind("<Control-c>", lambda e: text_widget.event_generate("<<Copy>>"))
    #     text_widget.bind("<Control-x>", lambda e: text_widget.event_generate("<<Cut>>"))
    #     text_widget.bind("<Control-v>", lambda e: text_widget.event_generate("<<Paste>>"))
    #     text_widget.bind("<Control-a>", self._select_all_text)

    #     # ----- Right-click context menu -----
    #     menu = tk.Menu(text_widget, tearoff=0)
    #     menu.add_command(label="Cut", command=lambda: text_widget.event_generate("<<Cut>>"))
    #     menu.add_command(label="Copy", command=lambda: text_widget.event_generate("<<Copy>>"))
    #     menu.add_command(label="Paste", command=lambda: text_widget.event_generate("<<Paste>>"))
    #     menu.add_separator()
    #     menu.add_command(label="Select All", command=lambda: self._select_all_text())

    #     def show_menu(event):
    #         menu.tk_popup(event.x_root, event.y_root)

    #     # Windows / Linux
    #     text_widget.bind("<Button-3>", show_menu)
    #     # macOS
    #     text_widget.bind("<Button-2>", show_menu)

    def _enable_text_copy_paste(self, text_widget: tk.Text):
        # --- Keyboard shortcuts (return "break" to prevent double handling) ---
        def _copy(_e=None):
            text_widget.event_generate("<<Copy>>")
            return "break"

        def _cut(_e=None):
            text_widget.event_generate("<<Cut>>")
            return "break"

        def _paste(_e=None):
            text_widget.event_generate("<<Paste>>")
            return "break"

        def _select_all(_e=None):
            text_widget.tag_add("sel", "1.0", "end-1c")
            return "break"

        text_widget.bind("<Control-c>", _copy)
        text_widget.bind("<Control-x>", _cut)
        text_widget.bind("<Control-v>", _paste)
        text_widget.bind("<Control-a>", _select_all)

        # # macOS support (optional but safe)
        # text_widget.bind("<Command-c>", _copy)
        # text_widget.bind("<Command-x>", _cut)
        # text_widget.bind("<Command-v>", _paste)
        # text_widget.bind("<Command-a>", _select_all)

        # # --- Right-click context menu ---
        # menu = tk.Menu(text_widget, tearoff=0)
        # menu.add_command(label="Cut", command=lambda: text_widget.event_generate("<<Cut>>"))
        # menu.add_command(label="Copy", command=lambda: text_widget.event_generate("<<Copy>>"))
        # menu.add_command(label="Paste", command=lambda: text_widget.event_generate("<<Paste>>"))
        # menu.add_separator()
        # menu.add_command(label="Select All", command=lambda: text_widget.tag_add("sel", "1.0", "end-1c"))

        # def show_menu(event):
        #     menu.tk_popup(event.x_root, event.y_root)

        # text_widget.bind("<Button-3>", show_menu)  # Windows/Linux
        # text_widget.bind("<Button-2>", show_menu)  # macOS


    def _select_all_text(self, event=None):
        widget = self.root.focus_get()
        if isinstance(widget, tk.Text):
            widget.tag_add("sel", "1.0", "end-1c")
            return "break"

    # def _build_tab_query1(self):
    #     frm = self.tab_query
    #     frm.columnconfigure(0, weight=1)
    #     frm.rowconfigure(2, weight=1)

    #     btns = tk.Frame(frm)
    #     btns.grid(row=0, column=0, sticky="ew", pady=(6, 10))
    #     btns.columnconfigure((0, 1, 2, 3), weight=1)

    #     tk.Button(btns, text="Create Sample CSVs", command=self._create_sample_csvs_threaded)\
    #         .grid(row=0, column=0, padx=5, sticky="ew")
    #     tk.Button(btns, text="Build / Upsert Index (Qdrant)", command=self._confirm_and_build_index)\
    #         .grid(row=0, column=1, padx=5, sticky="ew")
    #     tk.Button(btns, text="Ping Qdrant", command=self._ping_qdrant_threaded)\
    #         .grid(row=0, column=2, padx=5, sticky="ew")
    #     tk.Button(btns, text="Run Query", command=self._run_query_threaded)\
    #         .grid(row=0, column=3, padx=5, sticky="ew")

    #     tk.Label(frm, text="Enter your query (Ctrl+Enter to run):", font=("Arial", 12))\
    #         .grid(row=1, column=0, sticky="w", padx=6)

    #     self.query_text = tk.Text(frm, height=6, font=("Arial", 16))
    #     self.query_text.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
    #     self._enable_text_copy_paste(self.query_text)        
    #     self.query_text.bind("<Control-Return>", lambda _e: self._run_query_threaded())

    #     # # Enable standard clipboard shortcuts
    #     # self.query_text.bind("<Control-c>", lambda e: self.query_text.event_generate("<<Copy>>"))
    #     # self.query_text.bind("<Control-v>", lambda e: self.query_text.event_generate("<<Paste>>"))
    #     # self.query_text.bind("<Control-x>", lambda e: self.query_text.event_generate("<<Cut>>"))

    #     # # Also support Cmd on macOS (safe on Windows)
    #     # self.query_text.bind("<Command-c>", lambda e: self.query_text.event_generate("<<Copy>>"))
    #     # self.query_text.bind("<Command-v>", lambda e: self.query_text.event_generate("<<Paste>>"))
    #     # self.query_text.bind("<Command-x>", lambda e: self.query_text.event_generate("<<Cut>>"))


    # def _build_tab_query1(self):
    #     frm = self.tab_query
    #     frm.columnconfigure(0, weight=1)

    #     # Layout:
    #     #   row 0 = buttons
    #     #   row 1 = chat (grows)
    #     #   row 2 = input label
    #     #   row 3 = input box
    #     frm.rowconfigure(1, weight=1)

    #     btns = tk.Frame(frm)
    #     btns.grid(row=0, column=0, sticky="ew", pady=(6, 10))
    #     btns.columnconfigure((0, 1, 2), weight=1)

    #     # tk.Button(btns, text="Create Sample CSVs", command=self._create_sample_csvs_threaded) \
    #     #                .grid(row=0, column=0, padx=5, sticky="ew")
    #     tk.Button(btns, text="Build / Upsert Index (Qdrant)", command=self._confirm_and_build_index)  \
    #                    .grid(row=0, column=0, padx=5, sticky="ew")
    #     tk.Button(btns, text="Ping Qdrant", command=self._ping_qdrant_threaded)    \
    #                     .grid(row=0, column=1, padx=5, sticky="ew")
    #     tk.Button(btns, text="Run Query", command=self._run_query_threaded)    \
    #                     .grid(row=0, column=2, padx=5, sticky="ew")
    #     # tk.Button(btns, text="Clear Chat", command=self._clear_chat_threadsafe)            .grid(row=0, column=4, padx=5, sticky="ew")

    #     # Chat view (Query + Answer like a chatbot)
    #     self.chat_text = scrolledtext.ScrolledText(frm, font=("Arial", 13), wrap=tk.WORD)
    #     self.chat_text.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
    #     self._enable_text_copy_paste(self.chat_text)

    #     # Tags for nicer formatting
    #     self.chat_text.tag_configure("user_hdr", font=("Arial", 12, "bold"))
    #     self.chat_text.tag_configure("assistant_hdr", font=("Arial", 12, "bold"))
    #     self.chat_text.tag_configure("user_msg", font=("Arial", 13))
    #     self.chat_text.tag_configure("assistant_msg", font=("Arial", 13))

    #     self.chat_text.configure(state="disabled")

    #     tk.Label(frm, text="Enter your query (Ctrl+Enter to run):", font=("Arial", 12))            .grid(row=2, column=0, sticky="w", padx=6)

    #     self.query_text = tk.Text(frm, height=4, font=("Arial", 16))
    #     self.query_text.grid(row=3, column=0, sticky="ew", padx=6, pady=(0, 6))
    #     self._enable_text_copy_paste(self.query_text)
    #     self.query_text.bind("<Control-Return>", lambda _e: self._run_query_threaded())


    # def _build_tab_query2(self):
    #     frm = self.tab_query
    #     frm.columnconfigure(0, weight=1)

    #     # Layout:
    #     #   row 0 = buttons
    #     #   row 1 = chat (grows)
    #     #   row 2 = input label
    #     #   row 3 = input box
    #     frm.rowconfigure(1, weight=1)

    #     btns = tk.Frame(frm)
    #     btns.grid(row=0, column=0, sticky="ew", pady=(6, 10))
    #     btns.columnconfigure((0, 1, 2), weight=1)

    #     # tk.Button(btns, text="Create Sample CSVs", command=self._create_sample_csvs_threaded) \
    #     #                .grid(row=0, column=0, padx=5, sticky="ew")
    #     tk.Button(btns, text="Build / Upsert Index (Qdrant)", command=self._confirm_and_build_index)  \
    #                    .grid(row=0, column=0, padx=5, sticky="ew")
    #     tk.Button(btns, text="Ping Qdrant", command=self._ping_qdrant_threaded)    \
    #                     .grid(row=0, column=1, padx=5, sticky="ew")
    #     tk.Button(btns, text="Run Query", command=self._run_query_threaded)    \
    #                     .grid(row=0, column=2, padx=5, sticky="ew")
    #     # tk.Button(btns, text="Clear Chat", command=self._clear_chat_threadsafe)            .grid(row=0, column=4, padx=5, sticky="ew")

    #     # container in column=1
    #     prompts_container = tk.Frame(frm, height=10)
    #     prompts_container.grid(row=1, column=1, sticky="nsew", padx=6, pady=6)

    #     # IMPORTANT: allow this row/column to expand
    #     frm.grid_columnconfigure(1, weight=1)
    #     frm.grid_rowconfigure(1, weight=1)
    #     prompts_container.grid_rowconfigure(0, weight=1)
    #     prompts_container.grid_columnconfigure(0, weight=1)

    #     # PanedWindow (vertical splitter)
    #     paned = tk.PanedWindow(prompts_container, orient=tk.VERTICAL, sashwidth=6, sashrelief="raised")
    #     paned.grid(row=0, column=0, sticky="nsew")

    #     # --- chat_text panel ---
    #     chat_text_pane = tk.Frame(paned)
    #     chat_text_pane.grid_columnconfigure(0, weight=1)
                
    #     # Chat view (Query + Answer like a chatbot)
    #     self.chat_text = scrolledtext.ScrolledText(chat_text_pane, font=("Arial", 13), wrap=tk.WORD)
    #     self.chat_text.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
    #     self._enable_text_copy_paste(self.chat_text)

    #     # Tags for nicer formatting
    #     self.chat_text.tag_configure("user_hdr", font=("Arial", 12, "bold"))
    #     self.chat_text.tag_configure("assistant_hdr", font=("Arial", 12, "bold"))
    #     self.chat_text.tag_configure("user_msg", font=("Arial", 13))
    #     self.chat_text.tag_configure("assistant_msg", font=("Arial", 13))

    #     self.chat_text.configure(state="disabled")

    #     # --- query_text panel ---
    #     query_text_pane = tk.Frame(paned)
    #     query_text_pane.grid_columnconfigure(0, weight=1)

    #     tk.Label(query_text_pane, text="Enter your query (Ctrl+Enter to run):", font=("Arial", 12))            .grid(row=2, column=0, sticky="w", padx=6)

    #     self.query_text = tk.Text(query_text_pane, height=4, font=("Arial", 16))
    #     self.query_text.grid(row=3, column=0, sticky="ew", padx=6, pady=(0, 6))
    #     self._enable_text_copy_paste(self.query_text)
    #     self.query_text.bind("<Control-Return>", lambda _e: self._run_query_threaded())

    #     # Add both panes (minsize keeps them usable)
    #     paned.add(chat_text_pane, minsize=120)


    def _build_tab_query(self):
        frm = self.tab_query

        # main grid
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(1, weight=1)  # area under buttons grows

        # ---------------- Buttons row ----------------
        btns = tk.Frame(frm)
        btns.grid(row=0, column=0, sticky="ew", pady=(6, 10), padx=6)
        btns.columnconfigure((0, 1, 2, 3), weight=1)

        tk.Button(btns, text="Build / Upsert Index (Qdrant)", command=self._confirm_and_build_index)\
            .grid(row=0, column=0, padx=5, sticky="ew")
        tk.Button(btns, text="Ping Qdrant", command=self._ping_qdrant_threaded)\
            .grid(row=0, column=1, padx=5, sticky="ew")
        tk.Button(btns, text="Run Query", command=self._run_query_threaded)\
            .grid(row=0, column=2, padx=5, sticky="ew")

        # NEW button: uses /query_stream (does not change existing Run Query)
        tk.Button(btns, text="Run Query (Stream)", command=self._run_query_stream_threaded)\
            .grid(row=0, column=3, padx=5, sticky="ew")

        # ---------------- Main container (PanedWindow) ----------------
        container = tk.Frame(frm)
        container.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

        paned = tk.PanedWindow(container, orient=tk.VERTICAL, sashwidth=6, sashrelief="raised")
        paned.grid(row=0, column=0, sticky="nsew")

        # ===================== Chat pane =====================
        chat_text_pane = tk.Frame(paned)
        chat_text_pane.rowconfigure(0, weight=1)
        chat_text_pane.columnconfigure(0, weight=1)

        self.chat_text = scrolledtext.ScrolledText(chat_text_pane, font=("Arial", 13), wrap=tk.WORD)
        self.chat_text.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self._enable_text_copy_paste(self.chat_text)

        # Tags for nicer formatting
        self.chat_text.tag_configure("user_hdr", font=("Arial", 12, "bold"))
        self.chat_text.tag_configure("assistant_hdr", font=("Arial", 12, "bold"))
        self.chat_text.tag_configure("user_msg", font=("Arial", 13))
        self.chat_text.tag_configure("assistant_msg", font=("Arial", 13))
        self.chat_text.configure(state="disabled")

        # ===================== Query input pane =====================
        query_text_pane = tk.Frame(paned)
        query_text_pane.rowconfigure(1, weight=1)   # input grows
        query_text_pane.columnconfigure(0, weight=1)

        tk.Label(query_text_pane, text="Enter your query (Ctrl+Enter to run):", font=("Arial", 12))\
            .grid(row=0, column=0, sticky="w", padx=6, pady=(6, 2))

        # Scrollable + auto-size input (like Prompts in Settings)
        self.query_text = scrolledtext.ScrolledText(query_text_pane, font=("Arial", 16), wrap=tk.WORD)
        self.query_text.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._enable_text_copy_paste(self.query_text)
        self.query_text.bind("<Control-Return>", lambda _e: self._run_query_threaded())

        # Add both panes to the splitter
        paned.add(chat_text_pane, minsize=150)
        paned.add(query_text_pane, minsize=100)

    def _build_tab_results(self):
        frm = self.tab_results
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(0, weight=1)

        self.results_text = scrolledtext.ScrolledText(frm, font=("Consolas", 14))
        self.results_text.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

    def _build_tab_logs(self):
        frm = self.tab_logs
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(0, weight=1)

        self.logs_text = scrolledtext.ScrolledText(frm, font=("Consolas", 14))
        self.logs_text.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

    def _make_scrollable_frame(self, parent: tk.Widget) -> tk.Frame:
        """
        Returns an inner frame inside a Canvas+Scrollbar so we can scroll vertically.
        Put all settings widgets into the returned frame.
        """
        container = tk.Frame(parent)
        container.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(container, highlightthickness=0)
        vscroll = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)

        vscroll.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        inner = tk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_configure(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(event):
            # Make inner frame width follow canvas width
            canvas.itemconfig(window_id, width=event.width)

        inner.bind("<Configure>", _on_inner_configure)
        canvas.bind("<Configure>", _on_canvas_configure)

        # Mouse wheel support (Windows/macOS/Linux)
        def _on_mousewheel(event):
            # Windows: event.delta is +/-120
            # macOS: event.delta is small
            # Linux: uses Button-4/5
            if getattr(event, "delta", 0):
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_linux_scroll_up(_event):
            canvas.yview_scroll(-3, "units")

        def _on_linux_scroll_down(_event):
            canvas.yview_scroll(3, "units")

        # Bind when mouse enters/leaves the scroll area
        def _bind_wheel(_event):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            canvas.bind_all("<Button-4>", _on_linux_scroll_up)
            canvas.bind_all("<Button-5>", _on_linux_scroll_down)

        def _unbind_wheel(_event):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        inner.bind("<Enter>", _bind_wheel)
        inner.bind("<Leave>", _unbind_wheel)

        return inner

    def _build_tab_history(self):
        frm = self.tab_history
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(1, weight=1)

        top = tk.Frame(frm)
        top.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        top.columnconfigure(0, weight=1)

        tk.Label(top, text="Conversation History (from Redis):", font=("Arial", 12)).grid(row=0, column=0, sticky="w")

        btns = tk.Frame(top)
        btns.grid(row=0, column=1, sticky="e")

        # tk.Button(btns, text="Refresh", command=self._refresh_history).pack(side=tk.LEFT, padx=4)
        tk.Button(btns, text="Refresh", command=self._refresh_history_threaded).pack(side=tk.LEFT, padx=4)
        tk.Button(btns, text="Export (History+Logs+Results)", command=self._export_all).pack(side=tk.LEFT, padx=4)

        self.history_text = scrolledtext.ScrolledText(frm, font=("Consolas", 14))
        self.history_text.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        # initial load
        # self._refresh_history()
        self._refresh_history_threaded()


    # def _refresh_history1(self):
    #     try:
    #         self.history_text.delete("1.0", tk.END)

    #         rs = getattr(self, DEFAULT_REDIS_STORE, None)

    #         # ✅ auto retry init (useful if Redis started after GUI)
    #         if rs is None:
    #             try:
    #                 self._init_redis_store()
    #                 rs = getattr(self, DEFAULT_REDIS_STORE, None)
    #             except Exception:
    #                 pass

    #         if not rs:
    #             err = getattr(self, "redis_init_error", None)
    #             if err:
    #                 self.history_text.insert(tk.END, f"(Redis init failed: {err})\n")
    #             else:
    #                 self.history_text.insert(tk.END, "(Redis not initialized)\n")
    #             return

    #         if not rs.enabled:
    #             self.history_text.insert(tk.END, f"(Redis disabled: {rs.last_error or 'unknown'})\n")
    #             return

    #         if not rs.ping():
    #             self.history_text.insert(tk.END, f"(Redis unreachable: {rs.last_error or 'ping failed'})\n")
    #             return

    #         # how many history turns to show
    #         n = 5
    #         if hasattr(self, "history_turns_var"):
    #             try:
    #                 n = int(self.history_turns_var.get())
    #             except Exception:
    #                 n = 5
    #         n = max(1, n)

    #         # turns = rs.get_last_turns(n)
    #         resp = self.api.history_last(
    #             app_id=self.app_id_var.get(),
    #             user_id=self.user_id_var.get(),
    #             session_id=self.session_id_var.get(),
    #             n=n
    #         )
    #         turns = resp.get("items", [])            
    #         if not turns:
    #             self.history_text.insert(tk.END, "(No history yet)\n")
    #             return

    #         # show oldest first
    #         for t in reversed(turns):
    #             ts = t.get("ts", "")
    #             q = t.get("q", "")
    #             a = t.get("a", "")
    #             self.history_text.insert(tk.END, f"[{ts}]\nUser: {q}\nAssistant: {a}\n\n")

    #     except Exception as e:
    #         self.history_text.insert(tk.END, f"[ERROR] refresh_history: {e}\n")

    # def _refresh_history(self):
    #     # do UI clear fast
    #     self.history_text.delete("1.0", tk.END)
    #     self.history_text.insert(tk.END, "(Loading...)\n")

    #     def worker():
    #         try:
    #             rs = getattr(self, "redis_store", None)
    #             if rs is None:
    #                 # sync init is allowed here OR just async init + continue
    #                 self._init_redis_store()   # if you want init/refresh sync
    #                 rs = getattr(self, "redis_store", None)

    #             if not rs:
    #                 err = getattr(self, "redis_init_error", None)
    #                 msg = f"(Redis init failed: {err})\n" if err else "(Redis not initialized)\n"
    #                 self._ui_put("history_text", msg)
    #                 return

    #             # avoid ping freeze: ping inside worker thread
    #             if not rs.enabled:
    #                 self._ui_put("history_text", f"(Redis disabled: {rs.last_error or 'unknown'})\n")
    #                 return

    #             if not rs.ping():
    #                 self._ui_put("history_text", f"(Redis unreachable: {rs.last_error or 'ping failed'})\n")
    #                 return

    #             # fetch history via API (network) - also in worker thread
    #             n = 5
    #             try:
    #                 n = int(self.history_turns_var.get())
    #             except Exception:
    #                 n = 5
    #             n = max(1, n)

    #             resp = self.api.history_last(
    #                 app_id=self.app_id_var.get(),
    #                 user_id=self.user_id_var.get(),
    #                 session_id=self.session_id_var.get(),
    #                 n=n
    #             )
    #             turns = resp.get("items", [])
    #             if not turns:
    #                 self._ui_put("history_text", "(No history yet)\n")
    #                 return

    #             out = []
    #             for t in reversed(turns):
    #                 ts = t.get("ts", "")
    #                 q = t.get("q", "")
    #                 a = t.get("a", "")
    #                 out.append(f"[{ts}]\nUser: {q}\nAssistant: {a}\n\n")

    #             self._ui_put("history_text", "".join(out))

    #         except Exception as e:
    #             self._ui_put("history_text", f"[ERROR] refresh_history: {e}\n")

    #     threading.Thread(target=worker, daemon=True).start()

    def _set_history_text_threadsafe(self, text: str) -> None:
        # Always update Tk widgets from main thread
        def apply():
            try:
                self.history_text.delete("1.0", tk.END)
                self.history_text.insert(tk.END, text)
            except Exception:
                pass
        self.root.after(0, apply)


    def _refresh_history_threaded(self) -> None:
        # show immediate feedback on UI thread
        self._set_history_text_threadsafe("(Loading...)\n")

        def worker():
            try:
                # ✅ correct attribute: redis_store
                rs = getattr(self, "redis_store", None)

                # retry init if needed (do it SYNC here is OK because we are already in a thread)
                if rs is None:
                    self._init_redis_store()
                    rs = getattr(self, "redis_store", None)

                if not rs:
                    err = getattr(self, "redis_init_error", None)
                    if err:
                        self._set_history_text_threadsafe(f"(Redis init failed: {err})\n")
                    else:
                        self._set_history_text_threadsafe("(Redis not initialized)\n")
                    return

                if not rs.enabled:
                    self._set_history_text_threadsafe(f"(Redis disabled: {rs.last_error or 'unknown'})\n")
                    return

                # ping can block -> keep it in worker thread
                if not rs.ping():
                    self._set_history_text_threadsafe(f"(Redis unreachable: {rs.last_error or 'ping failed'})\n")
                    return

                # API call can block -> keep it in worker thread
                n = 5
                try:
                    n = int(self.history_turns_var.get())
                except Exception:
                    n = 5
                n = max(1, n)

                resp = self.api.history_last(
                    app_id=self.app_id_var.get(),
                    user_id=self.user_id_var.get(),
                    session_id=self.session_id_var.get(),
                    n=n
                )
                turns = resp.get("items", []) or []
                if not turns:
                    self._set_history_text_threadsafe("(No history yet)\n")
                    return

                out = []
                for t in reversed(turns):
                    ts = t.get("ts", "")
                    q = t.get("q", "")
                    a = t.get("a", "")
                    out.append(f"[{ts}]\nUser: {q}\nAssistant: {a}\n\n")

                self._set_history_text_threadsafe("".join(out))

            except Exception as e:
                self._set_history_text_threadsafe(f"[ERROR] refresh_history: {e}\n")

        threading.Thread(target=worker, daemon=True).start()

    def _export_to_project(self, kind: str, payload: dict) -> str:
        """Write payload to JSON file inside project folder; return path."""
        exports_dir = self.script_dir / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        fname = f"{kind}_{ts}.json"
        path = exports_dir / fname
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(path)

    def _export_history(self):
        self._export_payload(kind="history")

    def _export_logs(self):
        self._export_payload(kind="logs")

    def _export_results(self):
        self._export_payload(kind="results")

    def _export_payload(self, kind: str):
        try:
            if not getattr(self, DEFAULT_REDIS_STORE, None) or not self.redis_store.enabled:
                messagebox.showwarning("Warning", "Redis is disabled/unreachable. Nothing to export.")
                return

            payload_all = self.redis_store.export_all()
            if kind == "history":
                payload = {"meta": payload_all.get("meta", {}), "history": payload_all.get("history", [])}
                default_name = "rag_history_export"
            elif kind == "logs":
                payload = {"meta": payload_all.get("meta", {}), "logs": payload_all.get("logs", [])}
                # payload = self.api.get_logs(limit=2000, offset=0)
                default_name = "rag_logs_export"
            elif kind == "results":
                payload = {"meta": payload_all.get("meta", {}), "results": payload_all.get("results", [])}
                # payload = self.api.get_results(limit=2000, offset=0)
                default_name = "rag_results_export"
            else:
                payload = payload_all
                default_name = "rag_export_all"

            ts = time.strftime("%Y%m%d_%H%M%S")
            path = self._export_to_project(kind, payload)
            messagebox.showinfo("Info", f"Exported to: {path}")
            self._append_log(f"[Export] Wrote {kind} export to: {path}")
        except Exception as e:
            self._append_log(f"[ERROR] export_{kind}: {e}")
            messagebox.showwarning("Warning", f"Export failed: {e}")

    def _on_close(self):
        try:
            do_export = messagebox.askyesno("Exit", "Export History/Logs/Results to ./exports before closing?")
            if do_export:
                # Export 3 files automatically under project_folder/exports/
                try:
                    self._export_history()
                    self._export_logs()
                    self._export_results()
                    self._append_log("[Export] Auto-export on close completed.")
                except Exception as e:
                    self._append_log(f"[ERROR] Auto-export on close failed: {e}")
                    messagebox.showwarning("Warning", f"Auto-export failed: {e}")
            self.root.destroy()
        except Exception:
            self.root.destroy()

    def _export_all(self):
        try:
            if not getattr(self, DEFAULT_REDIS_STORE, None) or not self.redis_store.enabled:
                messagebox.showwarning("Warning", "Redis is disabled/unreachable. Nothing to export.")
                return
            # Export 3 files
            self._export_history()
            self._export_logs()
            self._export_results()
        except Exception as e:
            self._append_log(f"[ERROR] export_all: {e}")
            messagebox.showwarning("Warning", f"Export failed: {e}")

    def _build_tab_settings(self):
            # frm = self.tab_settings
            frm = self._make_scrollable_frame(self.tab_settings)
            frm.columnconfigure(1, weight=1)

            row = 0

            # root = self.tab_settings1
            # root.grid_rowconfigure(0, weight=1)   # scroll area
            # root.grid_rowconfigure(1, weight=0)   # prompt area fixed
            # root.grid_columnconfigure(0, weight=1)

            # # --- Scrollable upper area for most settings ---
            # scroll_parent = tk.Frame(root)
            # scroll_parent.grid(row=0, column=0, sticky="nsew")
            # frm = self._make_scrollable_frame(scroll_parent)
            # frm.columnconfigure(1, weight=1)

            # row = 0            

            tk.Label(frm, text="Qdrant URL:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            tk.Entry(frm, textvariable=self.qdrant_url).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            row += 1

            tk.Label(frm, text="Collection Prefix:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            tk.Entry(frm, textvariable=self.collection_prefix).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            row += 1

            tk.Label(frm, text="Retrieve top_k (Qdrant):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            tk.Spinbox(frm, from_=1, to=200, textvariable=self.topk_retrieve, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            row += 1

            tk.Label(frm, text="Use top_k (final contexts):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            tk.Spinbox(frm, from_=1, to=20, textvariable=self.topk_use, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            row += 1

            tk.Checkbutton(frm, text="Enable LLM reranking (top_k=10 → best 3)", variable=self.enable_rerank)\
                .grid(row=row, column=1, sticky="w", padx=6, pady=6)
            row += 1

            # tk.Label(frm, text="Text Group Lines (For Indexing Txt Files):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # tk.Spinbox(frm, from_=1, to=20, textvariable=self.text_group_lines, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            # chunk_row = tk.Frame(frm)
            # chunk_row.pack(fill="x", padx=8, pady=4)

            # ttk.Label(chunk_row, text="Chunk / Batch: (For Indexing Text Files):").pack(side="left")

            # ttk.Label(chunk_row, text="Lines").pack(side="left", padx=5)
            # ttk.Entry(chunk_row, textvariable=self.text_group_lines_var, width=6).pack(side="left")

            # ttk.Label(chunk_row, text="Chunk").pack(side="left", padx=5)
            # ttk.Entry(chunk_row, textvariable=self.txt_chunk_chars_var, width=8).pack(side="left")

            # ttk.Label(chunk_row, text="Overlap").pack(side="left", padx=5)
            # ttk.Entry(chunk_row, textvariable=self.txt_overlap_var, width=6).pack(side="left")

            # ttk.Label(chunk_row, text="Batch").pack(side="left", padx=5)
            # ttk.Entry(chunk_row, textvariable=self.batch_size_var, width=6).pack(side="left")
            # row += 1


            # tk.Label(frm, text="Text Group Lines (For Indexing Txt Files):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # tk.Spinbox(frm, from_=1, to=20, textvariable=self.text_group_lines, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            tk.Label(frm, text="Chunk / Batch: (For Indexing Text Files):").grid(row=row, column=0, sticky="w", padx=6, pady=6)

            chunk_row = tk.Frame(frm)
            chunk_row.grid(row=row, column=1, sticky="w", padx=6, pady=6)

            # ttk.Label(chunk_row, text="Chunk / Batch: (For Indexing Text Files):").pack(side="left")

            ttk.Label(chunk_row, text="Group Lines").grid(row=0, column=0, sticky="w")
            ttk.Entry(chunk_row, textvariable=self.text_group_lines_var, width=6).grid(row=0, column=1, padx=(4, 12), sticky="w")

            ttk.Label(chunk_row, text="Chunk").grid(row=0, column=2, sticky="w")
            ttk.Entry(chunk_row, textvariable=self.txt_chunk_chars_var, width=8).grid(row=0, column=3, padx=(4, 12), sticky="w")

            ttk.Label(chunk_row, text="Overlap").grid(row=0, column=4, sticky="w")
            ttk.Entry(chunk_row, textvariable=self.txt_overlap_var, width=6).grid(row=0, column=5, padx=(4, 12), sticky="w")

            ttk.Label(chunk_row, text="Batch").grid(row=0, column=6, sticky="w")
            ttk.Entry(chunk_row, textvariable=self.batch_size_var, width=6).grid(row=0, column=7, padx=(4, 12), sticky="w")
            row += 1

            # Chunking: Paragraph mode options
            tk.Label(frm, text="Paragraph mode (TXT chunking):").grid(row=row, column=0, sticky="w", padx=6, pady=6)

            para_row = tk.Frame(frm)
            para_row.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            para_row.columnconfigure(2, weight=1)

            tk.Checkbutton(para_row, text="Enable", variable=self.is_paragraph_enable).grid(row=0, column=0, sticky="w")
            tk.Label(para_row, text="End marker:").grid(row=0, column=1, sticky="w", padx=(10, 4))
            tk.Entry(para_row, textvariable=self.paragraph_end_str_var, width=14).grid(row=0, column=2, sticky="w")

            row += 1

            flags_row = tk.Frame(frm)
            flags_row.grid(row=row, column=1, sticky="w", padx=6, pady=(0, 6))
            tk.Checkbutton(flags_row, text="Include marker line", variable=self.include_marker_var).pack(side=tk.LEFT)
            tk.Checkbutton(flags_row, text="Marker contains", variable=self.marker_contains_var).pack(side=tk.LEFT, padx=(12, 0))

            row += 1

            # # Docs folder
            # tk.Label(frm, text="Docs Folder (for indexing):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # tk.Entry(frm, textvariable=self.docs_dir_var).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            # row += 1

            # # Docs folder (Entry + Browse button)
            # tk.Label(frm, text="Docs Folder (for indexing):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # docs_row = tk.Frame(frm)
            # docs_row.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            # docs_row.columnconfigure(0, weight=1)
            # tk.Entry(docs_row, textvariable=self.docs_dir_var).grid(row=0, column=0, sticky="ew")
            # tk.Button(docs_row, text="Browse...", command=self._browse_docs_dir).grid(row=0, column=1, padx=(8, 0))
            # row += 1   

            # Structured CSV lookup / exact filtering
            tk.Label(frm, text="Extract Fields from CSV Files:").grid(row=row, column=0, sticky="w", padx=6, pady=6)

            csv_extract_fields_row = tk.Frame(frm)
            csv_extract_fields_row.grid(row=row, column=1, sticky="w", padx=6, pady=6)

            tk.Checkbutton(
                csv_extract_fields_row,
                text="Enable Qdrant hybrid search for CSV : \n(Query/Search) \n(BM25 sparse + Dense embeddings + RRF)",
                variable=self.enable_qdrant_hybrid_search_csv_var, justify="left", anchor="w",
            ).grid(row=0, column=0, sticky="w", padx=6, pady=6)

            tk.Checkbutton(
                csv_extract_fields_row,
                text="Enable structured CSV lookup : \n(Indexing CSV) \n(store CSV columns as Qdrant payload fields)",
                variable=self.enable_structured_csv_lookup_var, justify="left",anchor="w",
            ).grid(row=0, column=1, sticky="w", padx=6, pady=6)

            tk.Checkbutton(
                csv_extract_fields_row,
                text="Exact filter first for key=value queries : \n(Query Search) \n(before vector similarity)",
                variable=self.enable_exact_filter_first_var, justify="left",anchor="w"
            ).grid(row=0, column=2, sticky="w", padx=6, pady=6)
            row += 1

            # Docs folder (Entry + Browse + Open)
            tk.Label(frm, text="Docs Folder (CSV/TXT for indexing):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            docs_row = tk.Frame(frm)
            docs_row.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            docs_row.columnconfigure(0, weight=1)
            tk.Entry(docs_row, textvariable=self.docs_dir_var).grid(row=0, column=0, sticky="ew")
            tk.Button(docs_row, text="Browse...", command=self._browse_docs_dir).grid(row=0, column=1, padx=(8, 0))
            tk.Button(docs_row, text="Open Folder", command=self._open_docs_dir).grid(row=0, column=2, padx=(8, 0))
            row += 1

            # # Rerank prompt template
            # tk.Label(frm, text="Rerank Prompt Template:").grid(row=row, column=0, sticky="nw", padx=6, pady=6)
            # self.rerank_prompt_text = scrolledtext.ScrolledText(frm, height=8, font=("Consolas", 10))
            # self.rerank_prompt_text.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            # self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())
            # row += 1

            # # Answer prompt template
            # tk.Label(frm, text="Answer Prompt Template:").grid(row=row, column=0, sticky="nw", padx=6, pady=6)
            # self.answer_prompt_text = scrolledtext.ScrolledText(frm, height=8, font=("Consolas", 10))
            # self.answer_prompt_text.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            # self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())
            # row += 1

            # # Rerank + Answer prompt templates (resizable by mouse)
            # tk.Label(frm, text="Rerank / Answer Prompt Templates:").grid(
            #     row=row, column=0, sticky="nw", padx=6, pady=6
            # )

            # # container in column=1
            # prompts_container = tk.Frame(frm)
            # prompts_container.grid(row=row, column=1, sticky="nsew", padx=6, pady=6)

            # # IMPORTANT: allow this row/column to expand
            # frm.grid_columnconfigure(1, weight=1)
            # frm.grid_rowconfigure(row, weight=1)
            # prompts_container.grid_rowconfigure(0, weight=1)
            # prompts_container.grid_columnconfigure(0, weight=1)

            # # PanedWindow (vertical splitter)
            # paned = tk.PanedWindow(prompts_container, orient=tk.VERTICAL, sashwidth=6, sashrelief="raised")
            # paned.grid(row=0, column=0, sticky="nsew")

            # # --- Rerank pane ---
            # rerank_pane = tk.Frame(paned)
            # rerank_pane.grid_columnconfigure(0, weight=1)

            # tk.Label(rerank_pane, text="Rerank Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            # self.rerank_prompt_text = scrolledtext.ScrolledText(rerank_pane, height=5, font=("Consolas", 10), wrap="word")
            # self.rerank_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
            # rerank_pane.grid_rowconfigure(1, weight=1)
            # self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())

            # # --- Answer pane ---
            # answer_pane = tk.Frame(paned)
            # answer_pane.grid_columnconfigure(0, weight=1)

            # tk.Label(answer_pane, text="Answer Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            # self.answer_prompt_text = scrolledtext.ScrolledText(answer_pane, height=5, font=("Consolas", 10), wrap="word")
            # self.answer_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
            # answer_pane.grid_rowconfigure(1, weight=1)
            # self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())

            # # Add both panes (minsize keeps them usable)
            # paned.add(rerank_pane, minsize=120)
            # paned.add(answer_pane, minsize=120)

            # # # ---- Set default split sizes (Rerank smaller, Answer bigger) ----
            # # prompts_container.update_idletasks()

            # # total_h = prompts_container.winfo_height()
            # # if total_h <= 1:
            # #     total_h = 400  # fallback

            # # default_rerank_h = max(140, int(total_h * 0.25))  # 25% height
            # # paned.sash_place(0, 0, default_rerank_h)

            # # # --- SET DEFAULT SPLIT (IMPORTANT) ---
            # # prompts_container.update_idletasks()  # ensure geometry is calculated

            # # total_height = prompts_container.winfo_height()
            # # default_rerank_height = max(140, int(total_height * 0.25))

            # # paned.sash_place(0, 0, default_rerank_height)

            # Rerank + Answer prompt templates (resizable by mouse)
            tk.Label(frm, text="Rerank / Answer Prompt Templates:").grid(
                row=row, column=0, sticky="nw", padx=6, pady=6
            )

            # container in column=1
            # prompts_container = tk.Frame(frm)
            # prompts_container.grid(row=row, column=1, sticky="nsew", padx=6, pady=6)

            # # ✅ FIXED HEIGHT for the whole prompts area
            # PROMPTS_HEIGHT = 200   # <-- change this value (ex: 180, 200, 240)
            # prompts_container.configure(height=PROMPTS_HEIGHT)
            # prompts_container.grid_propagate(False)   # IMPORTANT: keep the fixed height

            # container in column=1
            prompts_container = tk.Frame(frm, height=10)
            prompts_container.grid(row=row, column=1, sticky="nsew", padx=6, pady=6)

            # IMPORTANT: allow this row/column to expand
            frm.grid_columnconfigure(1, weight=1)
            frm.grid_rowconfigure(row, weight=1)
            prompts_container.grid_rowconfigure(0, weight=1)
            prompts_container.grid_columnconfigure(0, weight=1)

            # PanedWindow (vertical splitter)
            paned = tk.PanedWindow(prompts_container, orient=tk.VERTICAL, sashwidth=6, sashrelief="raised")
            paned.grid(row=0, column=0, sticky="nsew")

            # --- Rerank panel ---
            rerank_pane = tk.Frame(paned)
            rerank_pane.grid_columnconfigure(0, weight=1)

            tk.Label(rerank_pane, text="Rerank Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            self.rerank_prompt_text = scrolledtext.ScrolledText(rerank_pane, font=("Consolas", 13), wrap="word")
            self.rerank_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
            rerank_pane.grid_rowconfigure(1, weight=1)
            self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())

            # --- Answer panel ---
            answer_pane = tk.Frame(paned)
            answer_pane.grid_columnconfigure(0, weight=1)

            tk.Label(answer_pane, text="Answer Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            self.answer_prompt_text = scrolledtext.ScrolledText(answer_pane, font=("Consolas", 13), wrap="word")
            self.answer_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
            answer_pane.grid_rowconfigure(1, weight=1)
            self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())

            # --- Translate panel ---
            translate_pane = tk.Frame(paned)
            translate_pane.grid_columnconfigure(0, weight=1)

            tk.Checkbutton(translate_pane, text="Enable Auto Translate", variable=self.enable_auto_translate_var)\
                .grid(row=0, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            tk.Label(translate_pane, text="Translate Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            self.translate_prompt_text = scrolledtext.ScrolledText(translate_pane, font=("Consolas", 13), wrap="word")
            self.translate_prompt_text.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=4, pady=(0, 4))
            translate_pane.grid_rowconfigure(1, weight=1)
            self.translate_prompt_text.insert("1.0", self.translate_prompt_var.get())

            # --- Rewrite panel ---
            rewrite_pane = tk.Frame(paned)
            rewrite_pane.grid_columnconfigure(0, weight=1)

            ttk.Label(rewrite_pane, text="History Rewrite Turns").grid(row=0, column=1, sticky="w")
            ttk.Entry(rewrite_pane, textvariable=self.history_rewrite_turns_var, width=6).grid(row=0, column=2, padx=(4, 12), sticky="w")

            tk.Checkbutton(rewrite_pane, text="Enable Rewrite", variable=self.enable_rewrite_var)\
                .grid(row=0, column=3, sticky="w", padx=6, pady=6)
            
            tk.Label(rewrite_pane, text="Rewrite Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            self.rewrite_prompt_text = scrolledtext.ScrolledText(rewrite_pane, font=("Consolas", 13), wrap="word")
            self.rewrite_prompt_text.grid(row=1, column=0, columnspan=4, sticky="nsew", padx=4, pady=(0, 4))
            rewrite_pane.grid_rowconfigure(1, weight=1)
            self.rewrite_prompt_text.insert("1.0", self.rewrite_prompt_var.get())

            # Add both panes (minsize keeps them usable)
            paned.add(rerank_pane, minsize=120)
            paned.add(answer_pane, minsize=120)
            paned.add(translate_pane, minsize=120)
            paned.add(rewrite_pane, minsize=120)

            # prompts_container.update_idletasks()
            # h = prompts_container.winfo_height() or PROMPTS_HEIGHT

            # # Rerank small, Answer medium, Translate small
            # paned.sash_place(0, 0, int(h * 0.30))
            # paned.sash_place(1, 0, int(h * 0.70))

            row += 1


            # # MainProvider
            # tk.Label(frm, text="Main LLM Provider:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # ttk.Combobox(
            #     frm,
            #     values= ALL_PROVIDERS, #["ollama", "gemini", "openai"],
            #     textvariable=self.main_provider_var,
            #     state="readonly",
            #     width=15
            # ).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            # # EmbeddingProvider
            # tk.Label(frm, text="Embedding LLM Provider:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # ttk.Combobox(
            #     frm,
            #     values= ALL_PROVIDERS, #["ollama", "gemini", "openai"],
            #     textvariable=self.embedding_provider_var,
            #     state="readonly",
            #     width=15
            # ).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            # # TranslateProvider
            # tk.Label(frm, text="Translate LLM Provider:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # ttk.Combobox(
            #     frm,
            #     values= ALL_PROVIDERS, #["ollama", "gemini", "openai"],
            #     textvariable=self.translate_provider_var,
            #     state="readonly",
            #     width=15
            # ).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            # ---- LLM Providers (one row) ----
            tk.Label(frm, text="LLM Providers:").grid(
                row=row, column=0, sticky="w", padx=6, pady=6
            )

            providers_row = tk.Frame(frm)
            providers_row.grid(row=row, column=1, sticky="w", padx=6, pady=6)

            # --- Embedding Provider ---
            tk.Label(providers_row, text="Embedding").grid(row=0, column=0, sticky="w", padx=(0, 4))
            ttk.Combobox(
                providers_row,
                values=ALL_PROVIDERS,
                textvariable=self.embedding_provider_var,
                state="readonly",
                width=12
            ).grid(row=0, column=1, padx=(0, 14))

            # --- Main Provider ---
            tk.Label(providers_row, text="Main").grid(row=0, column=2, sticky="w", padx=(0, 4))
            ttk.Combobox(
                providers_row,
                values=ALL_PROVIDERS,
                textvariable=self.main_provider_var,
                state="readonly",
                width=12
            ).grid(row=0, column=3, padx=(0, 14))

            # --- Translate Provider ---
            tk.Label(providers_row, text="Translate").grid(row=0, column=4, sticky="w", padx=(0, 4))
            ttk.Combobox(
                providers_row,
                values=ALL_PROVIDERS,
                textvariable=self.translate_provider_var,
                state="readonly",
                width=12
            ).grid(row=0, column=5)

            # --- Rewrite Provider ---
            tk.Label(providers_row, text="Rewrite").grid(row=0, column=6, sticky="w", padx=(0, 4))
            ttk.Combobox(
                providers_row,
                values=ALL_PROVIDERS,
                textvariable=self.rewrite_provider_var,
                state="readonly",
                width=12
                ).grid(row=0, column=7)

            row += 1

            # Env file path
            # tk.Label(frm, text=".env File Path (keys of openai and gemini):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # tk.Entry(frm, textvariable=self.env_path_var).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            # row += 1
            tk.Label(frm, text=".env File Path (keys of openai and gemini):")\
                .grid(row=row, column=0, sticky="w", padx=6, pady=6)

            env_row = tk.Frame(frm)
            env_row.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            env_row.columnconfigure(0, weight=1)

            tk.Entry(env_row, textvariable=self.env_path_var)\
                .grid(row=0, column=0, sticky="ew")

            tk.Button(
                env_row,
                text="Open Folder",
                command=self._open_env_folder,
                width=12
            ).grid(row=0, column=1, padx=(8, 0))

            row += 1

            # 
            ttk.Separator(frm, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", padx=6, pady=(10, 6))
            row += 1

            tk.Label(frm, text="RAG API Base URL:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            tk.Entry(frm, textvariable=self.api_base_url_var).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            row += 1

            tk.Label(frm, text="Redis URL:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            tk.Entry(frm, textvariable=self.redis_url_var).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            row += 1

            ttk.Label(frm, text="Redis Store Key").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            ttk.Entry(frm, textvariable=self.redis_store_key_var, width=30).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            row += 1

            ttk.Label(frm, text="Redis Key Prefix").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            ttk.Entry(frm, textvariable=self.redis_prefix_var, width=30).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
            row += 1

            # ---- Data Ids row (single label + 3 fields) ----
            tk.Label(frm, text="Data Ids:").grid(row=row, column=0, sticky="w", padx=6, pady=6)

            ids_frame = tk.Frame(frm)
            ids_frame.grid(row=row, column=1, sticky="w", padx=6, pady=6)

            tk.Label(ids_frame, text="App ID:").grid(row=0, column=0, sticky="w")
            tk.Entry(ids_frame, textvariable=self.app_id_var, width=18)\
                .grid(row=0, column=1, padx=(4, 12), sticky="w")

            tk.Label(ids_frame, text="Session ID:").grid(row=0, column=2, sticky="w")
            tk.Entry(ids_frame, textvariable=self.session_id_var, width=18)\
                .grid(row=0, column=3, padx=(4, 12), sticky="w")

            tk.Label(ids_frame, text="User ID:").grid(row=0, column=4, sticky="w")
            tk.Entry(ids_frame, textvariable=self.user_id_var, width=18)\
                .grid(row=0, column=5, padx=(4, 0), sticky="w")

            row += 1

            # tk.Label(frm, text="History turns (for prompt):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # tk.Spinbox(frm, from_=0, to=50, textvariable=self.history_turns_var, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            # hist_row = ttk.Frame(frm)
            # hist_row.pack(fill="x", padx=8, pady=4)

            # ttk.Label(hist_row, text="History turns (for prompt):").pack(side="left")

            # ttk.Label(hist_row, text="Turns").pack(side="left", padx=5)
            # ttk.Entry(hist_row, textvariable=self.history_turns_var, width=6).pack(side="left")

            # ttk.Label(hist_row, text="Max").pack(side="left", padx=5)
            # ttk.Entry(hist_row, textvariable=self.history_max_turns_var, width=6).pack(side="left")

            # ttk.Label(hist_row, text="TTL(s)").pack(side="left", padx=5)
            # ttk.Entry(hist_row, textvariable=self.history_ttl_seconds_var, width=8).pack(side="left")
            # row += 1

            # tk.Label(frm, text="History turns (for prompt):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
            # tk.Spinbox(frm, from_=0, to=50, textvariable=self.history_turns_var, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
            # row += 1

            # ---- Data Ids row (single label + 3 fields) ----
            tk.Label(frm, text="History turns (for prompt):").grid(row=row, column=0, sticky="w", padx=6, pady=6)

            hist_row = tk.Frame(frm)
            hist_row.grid(row=row, column=1, sticky="w", padx=6, pady=6)

            # ttk.Label(hist_row, text="History turns (for prompt):").pack(side="left")

            ttk.Label(hist_row, text="Turns").grid(row=0, column=0, sticky="w")
            ttk.Entry(hist_row, textvariable=self.history_turns_var, width=6).grid(row=0, column=1, padx=(4, 12), sticky="w")

            ttk.Label(hist_row, text="Max").grid(row=0, column=2, sticky="w")
            ttk.Entry(hist_row, textvariable=self.history_max_turns_var, width=6).grid(row=0, column=3, padx=(4, 12), sticky="w")

            ttk.Label(hist_row, text="TTL(s)").grid(row=0, column=4, sticky="w")
            ttk.Entry(hist_row, textvariable=self.history_ttl_seconds_var, width=8).grid(row=0, column=5, padx=(4, 12), sticky="w")
            row += 1


            tk.Button(frm, text="Ping Redis", command=self._ping_redis).grid(row=row, column=1, sticky="w", padx=6, pady=(0, 10))
            row += 1

            tk.Button(frm, text="Apply Settings", command=self._apply_settings)\
            #     .grid(row=row, column=1, sticky="w", padx=6)
            
            # tk.Button(frm, text="Reset to Defaults", command=self._reset_to_defaults)\
            #     .grid(row=row, column=2, sticky="w", padx=6)

            # Buttons row (Apply / Reset side-by-side)
            btn_row = tk.Frame(frm)
            btn_row.grid(row=row, column=1, sticky="w", padx=6, pady=(10, 10))

            # tk.Button(
            #     btn_row,
            #     text="Apply Settings",
            #     command=self._apply_settings,
            #     width=16
            # ).pack(side=tk.LEFT)

            # tk.Button(
            #     btn_row,
            #     text="Reset to Defaults",
            #     command=self._reset_to_defaults,
            #     width=16
            # ).pack(side=tk.LEFT, padx=(10, 0))
            self.apply_settings_btn = tk.Button(
                btn_row,
                text="Apply Settings",
                command=self._apply_settings,
                width=16
            )
            self.apply_settings_btn.pack(side=tk.LEFT)

            self.reset_defaults_btn = tk.Button(
                btn_row,
                text="Reset to Defaults",
                command=self._reset_to_defaults,
                width=16
            )
            self.reset_defaults_btn.pack(side=tk.LEFT, padx=(10, 0))            
            row += 1

            # # --- Fixed prompt editor area (NOT in canvas) ---
            # prompts_container = tk.Frame(root)
            # prompts_container.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
            # prompts_container.grid_columnconfigure(0, weight=1)
            # prompts_container.grid_rowconfigure(0, weight=1)

            # tk.Label(prompts_container, text="Rerank / Answer Prompt Templates:", anchor="w")\
            #     .grid(row=0, column=0, sticky="ew", pady=(0, 4))

            # paned = tk.PanedWindow(prompts_container, orient=tk.VERTICAL, sashwidth=8, sashrelief="raised")
            # paned.grid(row=1, column=0, sticky="nsew")

            # # Rerank pane
            # rerank_pane = tk.Frame(paned)
            # rerank_pane.grid_columnconfigure(0, weight=1)
            # rerank_pane.grid_rowconfigure(1, weight=1)

            # tk.Label(rerank_pane, text="Rerank Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            # self.rerank_prompt_text = scrolledtext.ScrolledText(rerank_pane, height=5, font=("Consolas", 10), wrap="word")
            # self.rerank_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
            # self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())

            # # Answer pane
            # answer_pane = tk.Frame(paned)
            # answer_pane.grid_columnconfigure(0, weight=1)
            # answer_pane.grid_rowconfigure(1, weight=1)

            # tk.Label(answer_pane, text="Answer Prompt Template:").grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
            # self.answer_prompt_text = scrolledtext.ScrolledText(answer_pane, height=6, font=("Consolas", 10), wrap="word")
            # self.answer_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
            # self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())

            # paned.add(rerank_pane, minsize=120)
            # paned.add(answer_pane, minsize=120)

            # # Default split (rerank smaller)
            # prompts_container.update_idletasks()
            # total_h = prompts_container.winfo_height() or 400
            # paned.sash_place(0, 0, max(140, int(total_h * 0.30)))

            # # Give the prompts area a reasonable fixed height (so it’s visible)
            # prompts_container.configure(height=300)
            # prompts_container.pack_propagate(False)

        # ---------- Thread safe UI queue ----------
    
    # def _build_tab_settings(self):
    #     root = self.tab_settings

    #     # Use grid for the whole tab (better control than pack here)
    #     for w in root.winfo_children():
    #         w.destroy()

    #     root.grid_rowconfigure(0, weight=1)   # scroll area expands
    #     root.grid_rowconfigure(1, weight=0)   # prompt pane fixed height
    #     root.grid_columnconfigure(0, weight=1)

    #     # -------------------------
    #     # (A) Scrollable area
    #     # -------------------------
    #     scroll_parent = tk.Frame(root)
    #     scroll_parent.grid(row=0, column=0, sticky="nsew")

    #     frm = self._make_scrollable_frame(scroll_parent)
    #     frm.columnconfigure(1, weight=1)

    #     row = 0

    #     tk.Label(frm, text="Qdrant URL:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Entry(frm, textvariable=self.qdrant_url).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
    #     row += 1

    #     tk.Label(frm, text="Collection Prefix:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Entry(frm, textvariable=self.collection_prefix).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
    #     row += 1

    #     tk.Label(frm, text="Retrieve top_k (Qdrant):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Spinbox(frm, from_=1, to=200, textvariable=self.topk_retrieve, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     tk.Label(frm, text="Use top_k (final contexts):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Spinbox(frm, from_=1, to=20, textvariable=self.topk_use, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     tk.Checkbutton(frm, text="Enable LLM reranking (top_k=10 → best 3)", variable=self.enable_rerank)\
    #         .grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     tk.Label(frm, text="Text Group Lines (For Indexing Txt Files):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Spinbox(frm, from_=1, to=20, textvariable=self.text_group_lines, width=10).grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     # Docs folder (Entry + Browse + Open)
    #     tk.Label(frm, text="Docs Folder (for indexing):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     docs_row = tk.Frame(frm)
    #     docs_row.grid(row=row, column=1, sticky="ew", padx=6, pady=6)
    #     docs_row.columnconfigure(0, weight=1)
    #     tk.Entry(docs_row, textvariable=self.docs_dir_var).grid(row=0, column=0, sticky="ew")
    #     tk.Button(docs_row, text="Browse...", command=self._browse_docs_dir).grid(row=0, column=1, padx=(8, 0))
    #     tk.Button(docs_row, text="Open Folder", command=self._open_docs_dir).grid(row=0, column=2, padx=(8, 0))
    #     row += 1

    #     # Providers
    #     tk.Label(frm, text="Main LLM Provider:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     ttk.Combobox(
    #         frm,
    #         values=ALL_PROVIDERS,
    #         textvariable=self.main_provider_var,
    #         state="readonly",
    #         width=15
    #     ).grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     tk.Label(frm, text="Embedding LLM Provider:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     ttk.Combobox(
    #         frm,
    #         values=ALL_PROVIDERS,
    #         textvariable=self.embedding_provider_var,
    #         state="readonly",
    #         width=15
    #     ).grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     tk.Label(frm, text=".env File Path:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Entry(frm, textvariable=self.env_path_var).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
    #     row += 1

    #     ttk.Separator(frm, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", padx=6, pady=(10, 6))
    #     row += 1

    #     tk.Label(frm, text="Redis URL:").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Entry(frm, textvariable=self.redis_url_var).grid(row=row, column=1, sticky="ew", padx=6, pady=6)
    #     row += 1

    #     # Data Ids row
    #     tk.Label(frm, text="Data Ids:").grid(row=row, column=0, sticky="w", padx=6, pady=6)

    #     ids_frame = tk.Frame(frm)
    #     ids_frame.grid(row=row, column=1, sticky="w", padx=6, pady=6)

    #     tk.Label(ids_frame, text="App ID:").grid(row=0, column=0, sticky="w")
    #     tk.Entry(ids_frame, textvariable=self.app_id_var, width=18)\
    #         .grid(row=0, column=1, padx=(4, 12), sticky="w")

    #     tk.Label(ids_frame, text="Session ID:").grid(row=0, column=2, sticky="w")
    #     tk.Entry(ids_frame, textvariable=self.session_id_var, width=18)\
    #         .grid(row=0, column=3, padx=(4, 12), sticky="w")

    #     tk.Label(ids_frame, text="User ID:").grid(row=0, column=4, sticky="w")
    #     tk.Entry(ids_frame, textvariable=self.user_id_var, width=18)\
    #         .grid(row=0, column=5, padx=(4, 0), sticky="w")

    #     row += 1

    #     tk.Label(frm, text="History turns (for prompt):").grid(row=row, column=0, sticky="w", padx=6, pady=6)
    #     tk.Spinbox(frm, from_=0, to=50, textvariable=self.history_turns_var, width=10)\
    #         .grid(row=row, column=1, sticky="w", padx=6, pady=6)
    #     row += 1

    #     tk.Button(frm, text="Ping Redis", command=self._ping_redis)\
    #         .grid(row=row, column=1, sticky="w", padx=6, pady=(0, 10))
    #     row += 1

    #     # Apply / Reset buttons
    #     btn_row = tk.Frame(frm)
    #     btn_row.grid(row=row, column=1, sticky="w", padx=6, pady=(10, 10))

    #     tk.Button(btn_row, text="Apply Settings", command=self._apply_settings, width=16).pack(side=tk.LEFT)
    #     tk.Button(btn_row, text="Reset to Defaults", command=self._reset_to_defaults, width=16).pack(side=tk.LEFT, padx=(10, 0))
    #     row += 1

    #     # Add some bottom padding so last buttons aren't tight
    #     tk.Label(frm, text="").grid(row=row, column=0, pady=10)

    #     # -------------------------
    #     # (B) Fixed prompt area (NOT scrollable) => sash works
    #     # -------------------------
    #     prompts_container = tk.Frame(root)
    #     prompts_container.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
    #     prompts_container.grid_columnconfigure(0, weight=1)
    #     prompts_container.grid_rowconfigure(1, weight=1)

    #     tk.Label(prompts_container, text="Rerank / Answer Prompt Templates:", anchor="w")\
    #         .grid(row=0, column=0, sticky="ew", pady=(0, 4))

    #     paned = tk.PanedWindow(prompts_container, orient=tk.VERTICAL, sashwidth=8, sashrelief="raised")
    #     paned.grid(row=1, column=0, sticky="nsew")

    #     # Rerank pane
    #     rerank_pane = tk.Frame(paned)
    #     rerank_pane.grid_columnconfigure(0, weight=1)
    #     rerank_pane.grid_rowconfigure(1, weight=1)

    #     tk.Label(rerank_pane, text="Rerank Prompt Template:")\
    #         .grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
    #     self.rerank_prompt_text = scrolledtext.ScrolledText(rerank_pane, height=5, font=("Consolas", 10), wrap="word")
    #     self.rerank_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
    #     self.rerank_prompt_text.delete("1.0", tk.END)
    #     self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())

    #     # Answer pane
    #     answer_pane = tk.Frame(paned)
    #     answer_pane.grid_columnconfigure(0, weight=1)
    #     answer_pane.grid_rowconfigure(1, weight=1)

    #     tk.Label(answer_pane, text="Answer Prompt Template:")\
    #         .grid(row=0, column=0, sticky="w", padx=4, pady=(4, 2))
    #     self.answer_prompt_text = scrolledtext.ScrolledText(answer_pane, height=6, font=("Consolas", 10), wrap="word")
    #     self.answer_prompt_text.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
    #     self.answer_prompt_text.delete("1.0", tk.END)
    #     self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())

    #     paned.add(rerank_pane, minsize=120)
    #     paned.add(answer_pane, minsize=120)

    #     # Give prompts area a visible default height
    #     prompts_container.configure(height=320)
    #     prompts_container.pack_propagate(False)

    #     # Default split: rerank smaller
    #     prompts_container.update_idletasks()
    #     total_h = prompts_container.winfo_height() or 320
    #     paned.sash_place(0, 0, max(120, int(total_h * 0.35)))

    def _open_env_folder(self):
        path = self.env_path_var.get().strip()
        if not path:
            messagebox.showwarning("Warning", "No .env path specified.")
            return

        p = Path(path)

        # If user provided file path → open its parent folder
        if p.is_file():
            folder = p.parent
        else:
            folder = p

        if not folder.exists():
            messagebox.showwarning("Warning", f"Folder does not exist:\n{folder}")
            return

        try:
            if os.name == "nt":  # Windows
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":  # macOS
                subprocess.run(["open", str(folder)], check=False)
            else:  # Linux
                subprocess.run(["xdg-open", str(folder)], check=False)
        except Exception as e:
            messagebox.showwarning("Warning", f"Failed to open folder:\n{e}")

    def _ui_put(self, action: str, payload: Any = None):
        self.ui_queue.put((action, payload))

    # def _pump_ui_queue1(self):
    #     try:
    #         while True:
    #             action, payload = self.ui_queue.get_nowait()
    #             if action == "title":
    #                 self.root.title(str(payload))
    #             elif action == "log":
    #                 self._append_log(str(payload))
    #             elif action == "results":
    #                 self._set_results(str(payload))
    #             elif action == "warn":
    #                 messagebox.showwarning("Warning", str(payload))
    #             elif action == "info":
    #                 messagebox.showinfo("Info", str(payload))
    #     except queue.Empty:
    #         pass
    #     self.root.after(50, self._pump_ui_queue)


    def _pump_ui_queue(self):
        try:
            while True:
                action, payload = self.ui_queue.get_nowait()
                if action == "title":
                    self.root.title(str(payload))
                elif action == "log":
                    self._append_log(str(payload))
                elif action == "results":
                    self._set_results(str(payload))
                elif action == "chat_append":
                    # payload: {"role": "user"|"assistant", "text": "..."}
                    if isinstance(payload, dict):
                        self._chat_append(str(payload.get("role", "")), str(payload.get("text", "")))
                elif action == "chat_clear":
                    self._chat_clear()
                elif action == "query_clear":
                    try:
                        self.query_text.delete("1.0", tk.END)
                    except Exception:
                        pass
                elif action == "warn":
                    messagebox.showwarning("Warning", str(payload))
                elif action == "info":
                    messagebox.showinfo("Info", str(payload))
                elif action == "chat_stream_begin":
                    # self._append_log("[UI] chat_stream_begin received")
                    self._chat_stream_begin()
                elif action == "chat_stream_chunk":
                    # self._append_log(f"[UI] chat_stream_chunk received: {len(str(payload))} chars")
                    self._chat_stream_chunk(str(payload))
                elif action == "chat_stream_end":
                    # self._append_log("[UI] chat_stream_end received")
                    self._chat_stream_end()                   
        except queue.Empty:
            pass
        self.root.after(50, self._pump_ui_queue)

    def _append_log_for_provider(self):
        env_path_var_text = ""
        if(self.main_provider_var.get() != OLLAMA_PROVIDER):
            env_path_var_text = f", env={self.env_path_var.get()}"
        elif (self.translate_provider_var.get() != OLLAMA_PROVIDER):
            env_path_var_text = f", env={self.env_path_var.get()}"  
        elif (self.rewrite_provider_var.get() != OLLAMA_PROVIDER):
            env_path_var_text = f", env={self.env_path_var.get()}"
        elif (self.embedding_provider_var.get() != OLLAMA_PROVIDER):
                env_path_var_text = f", env={self.env_path_var.get()}"
        self._append_log(
            f"[Settings] Applied. main_provider={self.main_provider_var.get()}, embedding_provider={self.embedding_provider_var.get()} {env_path_var_text}"
        )

    def _append_log(self, text: str, is_threadsafe: bool = False):
        if is_threadsafe:
            self._append_log_threadsafe(text)
            return

        self.logs_text.insert(tk.END, text + "\n")
        try:
            if getattr(self, 'redis_store', None) and self.redis_store.enabled:
                self.redis_store.add_log(text)
        except Exception:
            pass
        self.logs_text.see(tk.END)

    # def _set_results(self, text: str):
    #     self.results_text.delete("1.0", tk.END)
    #     self.results_text.insert(tk.END, text)
    #     self.results_text.see(tk.END)
    #     self.nb.select(self.tab_results)
        try:
            if getattr(self, 'redis_store', None) and self.redis_store.enabled:
                self.redis_store.add_result({'rendered': text})
        except Exception:
            pass

    def _append_log_threadsafe(self, msg: str) -> None:
        # Safe from any thread (your UI queue pump will render it)
        self._ui_put("log", msg)

    def _clear_chat_threadsafe(self) -> None:
        # Safe from any thread
        self._ui_put("chat_clear")

    def _chat_clear(self) -> None:
        if not getattr(self, "chat_text", None):
            return
        self.chat_text.configure(state="normal")
        self.chat_text.delete("1.0", tk.END)
        self.chat_text.configure(state="disabled")

    # def _chat_stream_begin(self) -> None:
    #     if not getattr(self, "chat_text", None):
    #         return
    #     ts = time.strftime("%H:%M:%S")
    #     self.chat_text.configure(state="normal")
    #     self.chat_text.insert(tk.END, f"Assistant [{ts}]:\n", "assistant_hdr")
    #     self.chat_text.configure(state="disabled")

    # def _chat_stream_chunk(self, chunk: str) -> None:
    #     if not getattr(self, "chat_text", None):
    #         return
    #     self.chat_text.configure(state="normal")
    #     self.chat_text.insert(tk.END, chunk, "assistant_msg")
    #     self.chat_text.see(tk.END)
    #     self.chat_text.configure(state="disabled")

    # def _chat_stream_end(self) -> None:
    #     if not getattr(self, "chat_text", None):
    #         return
    #     self.chat_text.configure(state="normal")
    #     self.chat_text.insert(tk.END, "\n\n", "assistant_msg")
    #     self.chat_text.see(tk.END)
    #     self.chat_text.configure(state="disabled")

    def _chat_stream_begin(self) -> None:
        # self._ui_put("log", "[UI] chat_stream_begin called")  # proof
        if not getattr(self, "chat_text", None):
            return
        ts = time.strftime("%H:%M:%S")
        self.chat_text.configure(state="normal")
        self.chat_text.insert(tk.END, f"Assistant [{ts}]:\n", "assistant_hdr")
        self.chat_text.configure(state="disabled")


    # def _chat_stream_chunk(self, chunk: str) -> None:
    #     self._ui_put("log", f"[UI] chat_stream_chunk: {len(chunk)} chars")  # proof
    #     if not getattr(self, "chat_text", None):
    #         return
    #     self.chat_text.configure(state="normal")
    #     self.chat_text.insert(tk.END, chunk, "assistant_msg")
    #     self.chat_text.see(tk.END)
    #     self.chat_text.configure(state="disabled")

    def _chat_stream_chunk(self, chunk: str) -> None:
        if not getattr(self, "chat_text", None):
            return
        self.chat_text.configure(state="normal")
        self.chat_text.insert(tk.END, chunk, "assistant_msg")
        self.chat_text.see(tk.END)
        self.chat_text.configure(state="disabled")
        self.root.update_idletasks()  # forces refresh during streaming

    def _chat_stream_end(self) -> None:
        # self._ui_put("log", "[UI] chat_stream_end called")  # proof
        if not getattr(self, "chat_text", None):
            return
        self.chat_text.configure(state="normal")
        self.chat_text.insert(tk.END, "\n\n", "assistant_msg")
        self.chat_text.see(tk.END)
        self.chat_text.configure(state="disabled")

    def _chat_append(self, role: str, text: str) -> None:
        if not getattr(self, "chat_text", None):
            return
        role_norm = (role or "").strip().lower()
        hdr = "You" if role_norm in ("user", "human") else "Assistant"
        hdr_tag = "user_hdr" if hdr == "You" else "assistant_hdr"
        msg_tag = "user_msg" if hdr == "You" else "assistant_msg"

        ts = time.strftime("%H:%M:%S")
        self.chat_text.configure(state="normal")
        self.chat_text.insert(tk.END, f"{hdr} [{ts}]:\n", hdr_tag)
        self.chat_text.insert(tk.END, (text or "").rstrip() + "\n\n", msg_tag)
        self.chat_text.see(tk.END)
        self.chat_text.configure(state="disabled")

    def _set_results(self, text: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        self.results_text.insert(tk.END, f"\n{'='*80}\n[{ts}] New Result\n{'='*80}\n")
        self.results_text.insert(tk.END, text + "\n")
        self.results_text.see(tk.END)
        # self.nb.select(self.tab_results) # Switch to results tab

    # ---------- Settings helper methods ----------
    def _load_settings_file(self) -> Dict[str, Any]:
        return load_settings(self.settings_path)

    # def _save_settings_file(self) -> None:
    #     data = {
    #         # "api_base_url": self.api_base_url_var.get(),
    #         "qdrant_url": self.qdrant_url.get(),
    #         "collection_prefix": self.collection_prefix.get(),
    #         "topk_retrieve": int(self.topk_retrieve.get()),
    #         "topk_use": int(self.topk_use.get()),
    #         "enable_rerank": bool(self.enable_rerank.get()),

    #         "text_group_lines": int(self.text_group_lines_var.get()),
    #         "txt_chunk_chars": int(self.txt_chunk_chars_var.get()),
    #         "txt_overlap": int(self.txt_overlap_var.get()),
    #         "batch_size": int(self.batch_size_var.get()),

    #         "is_paragraph_enable": bool(self.is_paragraph_enable.get()),
    #         "paragraph_end_str": self.paragraph_end_str_var.get(),
    #         "include_marker": bool(self.include_marker_var.get()),
    #         "marker_contains": bool(self.marker_contains_var.get()),  

    #         "enable_structured_csv_lookup": bool(self.enable_structured_csv_lookup_var.get()),
    #         "enable_exact_filter_first": bool(self.enable_exact_filter_first_var.get()),
            
    #         "docs_dir": self.docs_dir_var.get(),

    #         "rerank_prompt_template": self.rerank_prompt_var.get(),
    #         "answer_prompt_template": self.answer_prompt_var.get(),
    #         "translate_prompt_template": self.translate_prompt_var.get(),
    #         "enable_auto_translate": self.enable_auto_translate_var.get(),

    #         "embedding_model": self.embedding_model,
    #         "main_model": self.main_model,
    #         "translate_model": self.translate_model,

    #         "main_provider": self.main_provider_var.get(),
    #         "embedding_provider": self.embedding_provider_var.get(),
    #         "translate_provider": self.translate_provider_var.get(),

    #         "env_path": self.env_path_var.get(),

    #         "redis_url": self.redis_url_var.get(),
    #         "redis_store_key": self.redis_store_key_var.get(),
    #         "redis_prefix": self.redis_prefix_var.get(),

    #         "app_id": self.app_id_var.get(),
    #         "session_id": self.session_id_var.get(),
    #         "user_id": self.user_id_var.get(),

    #         "history_turns": int(self.history_turns_var.get()),
    #         "history_max_turns": int(self.history_max_turns_var.get()),
    #         "history_ttl_seconds": int(self.history_ttl_seconds_var.get())
    #     }
    #     # dataForSave : dict[str, Any]= {"api_base_url": self.api_base_url_var.get()}
    #     dataForSave = {
    #         "api_base_url": self.api_base_url_var.get(),
    #         **data
    #     }
    #     save_settings(self.settings_path, dataForSave)

    #     #---
    #     # Update API client base url
    #     self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #     # Push settings to the API (API owns the engine + Redis)
    #     # settings_patch = {
    #     #     "qdrant_url": self.qdrant_url.get(),
    #     #     "collection_prefix": self.collection_prefix.get(),
    #     #     "topk_retrieve": int(self.topk_retrieve.get()),
    #     #     "topk_use": int(self.topk_use.get()),
    #     #     "enable_rerank": bool(self.enable_rerank.get()),
    #     #     "text_group_lines": int(self.text_group_lines.get()),
    #     #     "docs_dir": self.docs_dir_var.get(),
    #     #     "rerank_prompt_template": self.rerank_prompt_var.get(),
    #     #     "answer_prompt_template": self.answer_prompt_var.get(),
    #     #     "translate_prompt_template": self.translate_prompt_var.get(),
    #     #     "enable_auto_translate": self.enable_auto_translate_var.get(),            
    #     #     "embedding_model": self.embedding_model,
    #     #     "main_model": self.main_model,
    #     #     "translate_model": self.translate_model,
    #     #     "main_provider": self.main_provider_var.get(),
    #     #     "embedding_provider": self.embedding_provider_var.get(),
    #     #     "translate_provider": self.translate_provider_var.get(),
    #     #     "env_path": self.env_path_var.get(),
    #     #     "redis_url": self.redis_url_var.get(),
    #     #     "app_id": self.app_id_var.get(),
    #     #     "session_id": self.session_id_var.get(),
    #     #     "user_id": self.user_id_var.get(),
    #     #     "history_turns": int(self.history_turns_var.get()),
    #     # }

    #     try:
    #         self.api.update_settings(data)
    #         self._append_log(f"[API] Settings pushed to: {self.api.base_url}")
    #     except Exception as e:
    #         self._append_log(f"[ERROR] Failed pushing settings to API: {e}")

    #-- thread-safe helpers for settings apply --
    # def _append_log_threadsafe(self, msg: str) -> None:
    #     # Uses your existing queue → safe from threads
    #     self._ui_put("log", msg)

    # def _set_settings_buttons_enabled(self, enabled: bool) -> None:
    #     state = tk.NORMAL if enabled else tk.DISABLED

    #     def _apply():
    #         if hasattr(self, "apply_settings_btn"):
    #             self.apply_settings_btn.config(state=state)
    #         if hasattr(self, "reset_defaults_btn"):
    #             self.reset_defaults_btn.config(state=state)

    #     # UI updates must be on main thread
    #     self.root.after(0, _apply)

    # def _collect_settings_payload(self) -> dict:
    #     # Pull latest templates from text widgets (must be done on UI thread)
    #     if hasattr(self, "rerank_prompt_text"):
    #         self.rerank_prompt_var.set(self.rerank_prompt_text.get("1.0", tk.END).rstrip())
    #     if hasattr(self, "answer_prompt_text"):
    #         self.answer_prompt_var.set(self.answer_prompt_text.get("1.0", tk.END).rstrip())
    #     if hasattr(self, "translate_prompt_text"):
    #         self.translate_prompt_var.set(self.translate_prompt_text.get("1.0", tk.END).rstrip())

    #     return {
    #         "qdrant_url": self.qdrant_url.get(),
    #         "collection_prefix": self.collection_prefix.get(),
    #         "topk_retrieve": int(self.topk_retrieve.get()),
    #         "topk_use": int(self.topk_use.get()),
    #         "enable_rerank": bool(self.enable_rerank.get()),
    #         "text_group_lines": int(self.text_group_lines_var.get()),
    #         "txt_chunk_chars": int(self.txt_chunk_chars_var.get()),
    #         "txt_overlap": int(self.txt_overlap_var.get()),
    #         "batch_size": int(self.batch_size_var.get()),
    #         "is_paragraph_enable": bool(self.is_paragraph_enable.get()),
    #         "paragraph_end_str": self.paragraph_end_str_var.get(),
    #         "include_marker": bool(self.include_marker_var.get()),
    #         "marker_contains": bool(self.marker_contains_var.get()),
    #         "docs_dir": self.docs_dir_var.get(),
    #         "rerank_prompt_template": self.rerank_prompt_var.get(),
    #         "answer_prompt_template": self.answer_prompt_var.get(),
    #         "translate_prompt_template": self.translate_prompt_var.get(),
    #         "enable_auto_translate": bool(self.enable_auto_translate_var.get()),
    #         "embedding_model": self.embedding_model,
    #         "main_model": self.main_model,
    #         "translate_model": self.translate_model,
    #         "main_provider": self.main_provider_var.get(),
    #         "embedding_provider": self.embedding_provider_var.get(),
    #         "translate_provider": self.translate_provider_var.get(),
    #         "env_path": self.env_path_var.get(),
    #         "redis_url": self.redis_url_var.get(),
    #         "redis_store_key": self.redis_store_key_var.get(),
    #         "redis_prefix": self.redis_prefix_var.get(),
    #         "app_id": self.app_id_var.get(),
    #         "session_id": self.session_id_var.get(),
    #         "user_id": self.user_id_var.get(),
    #         "history_turns": int(self.history_turns_var.get()),
    #         "history_max_turns": int(self.history_max_turns_var.get()),
    #         "history_ttl_seconds": int(self.history_ttl_seconds_var.get()),
    #     }

    # def _push_settings_async(self, payload: dict) -> None:
    #     # Disable buttons immediately (UI)
    #     self._set_settings_buttons_enabled(False)

    #     # Set base URL (UI thread ok)
    #     self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #     def worker():
    #         try:
    #             # 1) Save locally (fast)
    #             data_for_save = {"api_base_url": self.api_base_url_var.get(), **payload}
    #             save_settings(self.settings_path, data_for_save)
    #             self._append_log_threadsafe(f"[Settings] Saved to: {self.settings_path}")

    #             # 2) Push to API (can block → thread)
    #             self.api.update_settings(payload)
    #             self._append_log_threadsafe(f"[API] Settings pushed to: {self.api.base_url}")

    #             # 3) Redis init/ping can block → do it in thread too
    #             # BUT: _init_redis_store logs into UI; so call it via UI thread safely.
    #             self.root.after(0, self._init_redis_store)

    #             self._append_log_threadsafe("[Settings] Apply finished.")
    #         except Exception as e:
    #             self._append_log_threadsafe(f"[ERROR] Apply failed: {e}")
    #             self._ui_put("warn", f"Apply failed: {e}")
    #         finally:
    #             self._set_settings_buttons_enabled(True)

    #     threading.Thread(target=worker, daemon=True).start()

    def _append_log_threadsafe(self, msg: str) -> None:
        # Safe from any thread (your UI queue pump will render it)
        self._ui_put("log", msg)

    # def _set_settings_buttons_enabled1(self, enabled: bool) -> None:
    #     state = tk.NORMAL if enabled else tk.DISABLED

    #     # def apply_state():
    #     #     btn = getattr(self, "apply_settings_btn", None)
    #     #     if btn is not None:
    #     #         btn.config(state=state)

    #     #     btn = getattr(self, "reset_defaults_btn", None)
    #     #     if btn is not None:
    #     #         btn.config(state=state)

    #     def apply_state():
    #         apply_state_obj("apply_settings_btn")
    #         apply_state_obj("reset_defaults_btn")
    #         apply_state_obj("main_combo")
    #         apply_state_obj("embedding_combo")
    #         apply_state_obj("translate_combo")
    #         # btn = getattr(self, "apply_settings_btn", None)
    #         # if btn is not None:
    #         #     btn.config(state=state)

    #         # btn = getattr(self, "reset_defaults_btn", None)
    #         # if btn is not None:
    #         #     btn.config(state=state)

    #     def apply_state_obj(objStr: str):
    #         obj = getattr(self, objStr, None)
    #         if obj is not None:
    #             obj.config(state=state)

    #     # Always update widgets on main thread
    #     self.root.after(0, apply_state)

    def _set_settings_buttons_enabled(self, enabled: bool) -> None:
        btn_state = tk.NORMAL if enabled else tk.DISABLED
        combo_state = "readonly" if enabled else "disabled"

        def apply_state_obj(obj_name: str, *, is_combo: bool = False):
            obj = getattr(self, obj_name, None)
            if obj is None:
                return
            try:
                if is_combo:
                    obj.configure(state=combo_state)   # ttk.Combobox uses 'readonly/disabled'
                else:
                    obj.configure(state=btn_state)     # tk.Button uses NORMAL/DISABLED
            except Exception:
                pass

        def apply_state():
            apply_state_obj("apply_settings_btn", is_combo=False)
            apply_state_obj("reset_defaults_btn", is_combo=False)

            apply_state_obj("main_combo", is_combo=True)
            apply_state_obj("embedding_combo", is_combo=True)
            apply_state_obj("translate_combo", is_combo=True)
            apply_state_obj("rewrite_combo", is_combo=True)

        self.root.after(0, apply_state)

    def _collect_settings_payload(self) -> dict:
        # IMPORTANT: must be called on UI thread (Tk variables / Text widgets)
        if hasattr(self, "rerank_prompt_text"):
            self.rerank_prompt_var.set(self.rerank_prompt_text.get("1.0", tk.END).rstrip())
        if hasattr(self, "answer_prompt_text"):
            self.answer_prompt_var.set(self.answer_prompt_text.get("1.0", tk.END).rstrip())
        if hasattr(self, "translate_prompt_text"):
            self.translate_prompt_var.set(self.translate_prompt_text.get("1.0", tk.END).rstrip())
        if hasattr(self, "rewrite_prompt_text"):
            self.rewrite_prompt_var.set(self.rewrite_prompt_text.get("1.0", tk.END).rstrip())

        ht = int(self.history_turns_var.get())
        hrt = int(self.history_rewrite_turns_var.get()) if hasattr(self, "history_rewrite_turns_var") else ht
        if hrt > ht:
            hrt = ht
            try:
                self.history_rewrite_turns_var.set(hrt)
            except Exception:
                pass

        return {
            "qdrant_url": self.qdrant_url.get(),
            "collection_prefix": self.collection_prefix.get(),
            "topk_retrieve": int(self.topk_retrieve.get()),
            "topk_use": int(self.topk_use.get()),
            "enable_rerank": bool(self.enable_rerank.get()),

            "text_group_lines": int(self.text_group_lines_var.get()),
            "txt_chunk_chars": int(self.txt_chunk_chars_var.get()),
            "txt_overlap": int(self.txt_overlap_var.get()),
            "batch_size": int(self.batch_size_var.get()),

            "is_paragraph_enable": bool(self.is_paragraph_enable.get()),
            "paragraph_end_str": self.paragraph_end_str_var.get(),
            "include_marker": bool(self.include_marker_var.get()),
            "marker_contains": bool(self.marker_contains_var.get()),

            "enable_structured_csv_lookup": bool(self.enable_structured_csv_lookup_var.get()),
            "enable_exact_filter_first": bool(self.enable_exact_filter_first_var.get()),
            "enable_qdrant_hybrid_search_csv": bool(self.enable_qdrant_hybrid_search_csv_var.get()),
            
            "docs_dir": self.docs_dir_var.get(),

            "rerank_prompt_template": self.rerank_prompt_var.get(),
            "answer_prompt_template": self.answer_prompt_var.get(),
            "translate_prompt_template": self.translate_prompt_var.get(),
            "rewrite_prompt_template": self.rewrite_prompt_var.get(),
            "enable_auto_translate": bool(self.enable_auto_translate_var.get()),
            "enable_rewrite": bool(self.enable_rewrite_var.get()),

            "embedding_model": self.embedding_model,
            "main_model": self.main_model,
            "translate_model": self.translate_model,
            "rewrite_model": self.rewrite_model,

            "main_provider": self.main_provider_var.get(),
            "embedding_provider": self.embedding_provider_var.get(),
            "translate_provider": self.translate_provider_var.get(),
            "rewrite_provider": self.rewrite_provider_var.get(),

            "env_path": self.env_path_var.get(),

            "redis_url": self.redis_url_var.get(),
            "redis_store": self.redis_store_key_var.get(),
            "redis_prefix": self.redis_prefix_var.get(),

            "app_id": self.app_id_var.get(),
            "session_id": self.session_id_var.get(),
            "user_id": self.user_id_var.get(),

            "history_turns": ht,
            "history_rewrite_turns": hrt,
            "history_max_turns": int(self.history_max_turns_var.get()),
            "history_ttl_seconds": int(self.history_ttl_seconds_var.get()),
        }

    def _run_settings_job_async(
        self,
        *,
        action_name: str,
        # payload: dict,
        do_api_reset_first: bool = False,
        show_info_message: str | None = None,
    ) -> None:
        """
        Shared non-freezing settings pipeline:
        1) Save locally
        2) Push to API (or reset then push)
        3) Re-init Redis (scheduled on UI thread)
        """
        self._set_settings_buttons_enabled(False)

        # Apply base url once (UI thread)
        self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

        def worker():
            try:
                self._append_log_threadsafe(f"[Settings] {action_name} ...")

                # 1) Save locally (fast)
                # data_for_save = {"api_base_url": self.api_base_url_var.get(), **payload}
                # save_settings(self.settings_path, data_for_save)
                payload = self._save_settings_file_local_only()
                self._append_log_threadsafe(f"[Settings] Saved to: {self.settings_path}")

                # 2) API work (can block) -> run here in background thread
                if do_api_reset_first:  # Reset Case
                    try:
                        self.api.reset_settings()
                        self._append_log_threadsafe(f"[API] Reset done: {self.api.base_url}")
                    except Exception as e:
                        self._append_log_threadsafe(f"[WARN] API reset failed: {e}")
                else:                   # Update Case
                    try:
                        self.api.update_settings(payload)
                        self._append_log_threadsafe(f"[API] Settings pushed to: {self.api.base_url}")
                    except Exception as e:
                        self._append_log_threadsafe(f"[WARN] Failed pushing settings to API: {e}")

                # 3) Redis init/ping can block -> but your _init_redis_store touches UI/logs
                # so schedule it on UI thread (still avoids freezing on long API calls).
                # self.root.after(0, self._init_redis_store)
                self._init_redis_store_async()

                if show_info_message:
                    self._ui_put("info", show_info_message)

                self._append_log_threadsafe(f"[Settings] {action_name} finished.")

            except Exception as e:
                self._append_log_threadsafe(f"[ERROR] {action_name} failed: {e}")
                self._ui_put("warn", f"{action_name} failed: {e}")
            finally:
                self._set_settings_buttons_enabled(True)

        threading.Thread(target=worker, daemon=True).start()

# ---------- Settings apply ----------
    # def _apply_settings1(self):
    #     # Pull latest templates from text widgets
    #     if hasattr(self, "rerank_prompt_text"):
    #         self.rerank_prompt_var.set(self.rerank_prompt_text.get("1.0", tk.END).rstrip())
    #     if hasattr(self, "answer_prompt_text"):
    #         self.answer_prompt_var.set(self.answer_prompt_text.get("1.0", tk.END).rstrip())

    #     # Update docs folder path
    #     self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
    #     self.csv_dir.mkdir(parents=True, exist_ok=True)
    #     self._append_log(f"[Docs] Using folder: {self.csv_dir}")

    #     self._load_env_from_settings()

    #     # Update API client base url
    #     self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #     # # Push settings to the API (API owns the engine + Redis)
    #     # settings_patch = {
    #     #     "qdrant_url": self.qdrant_url.get(),
    #     #     "collection_prefix": self.collection_prefix.get(),
    #     #     "topk_retrieve": int(self.topk_retrieve.get()),
    #     #     "topk_use": int(self.topk_use.get()),
    #     #     "enable_rerank": bool(self.enable_rerank.get()),
    #     #     "text_group_lines": int(self.text_group_lines.get()),
    #     #     "docs_dir": self.docs_dir_var.get(),
    #     #     "rerank_prompt_template": self.rerank_prompt_var.get(),
    #     #     "answer_prompt_template": self.answer_prompt_var.get(),
    #     #     "embedding_model": self.embedding_model,
    #     #     "main_model": self.main_model,
    #     #     "main_provider": self.main_provider_var.get(),
    #     #     "embedding_provider": self.embedding_provider_var.get(),
    #     #     "env_path": self.env_path_var.get(),
    #     #     "redis_url": self.redis_url_var.get(),
    #     #     "app_id": self.app_id_var.get(),
    #     #     "session_id": self.session_id_var.get(),
    #     #     "user_id": self.user_id_var.get(),
    #     #     "history_turns": int(self.history_turns_var.get()),
    #     # }

    #     # try:
    #     #     self.api.update_settings(settings_patch)
    #     #     self._append_log(f"[API] Settings pushed to: {self.api.base_url}")
    #     # except Exception as e:
    #     #     self._append_log(f"[ERROR] Failed pushing settings to API: {e}")

    #     self._append_log(f"[Settings] Applied. API={self.api.base_url}, Qdrant={self.qdrant_url.get()}, prefix={self.collection_prefix.get()}, docs_dir={self.csv_dir}")
        
    #     self._append_log_for_provider()

    #     # env_path_var_text = ""
    #     # if(self.provider_var.get() != OLLAMA_PROVIDER):
    #     #     env_path_var_text = f", env={self.env_path_var.get()}"

    #     # self._append_log(
    #     #     f"[Settings] Applied. provider={self.provider_var.get()} {env_path_var_text}"
    #     # )

    #     # SAVE to rag_settings.json
    #     try:
    #         self._save_settings_file()
    #         self._append_log(f"[Settings] Saved to: {self.settings_path}")
    #     except Exception as e:
    #         self._append_log(f"[ERROR] Failed saving settings: {e}")        

    # # def _apply_settings(self):
    # #     # recreate engine with new qdrant url/prefix; keep models
    # #     self.engine = self._make_engine()
    # #     self._append_log(f"[Settings] Applied. Qdrant={self.qdrant_url.get()}, prefix={self.collection_prefix.get()}")

    #     # (Redis runs in the API)
    #     # re-init Redis
    #     self._init_redis_store()
   
    #     # SAVE to rag_settings.json
    #     try:
    #         self._save_settings_file()
    #         self._append_log(f"[Settings] Saved to: {self.settings_path}")
    #     except Exception as e:
    #         self._append_log(f"[ERROR] Failed saving settings: {e}")        

    # def _apply_settings2(self):
    #     # Update docs folder on UI thread (fast)
    #     self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
    #     self.csv_dir.mkdir(parents=True, exist_ok=True)
    #     self._append_log(f"[Docs] Using folder: {self.csv_dir}")

    #     # Load env on UI thread (usually fast)
    #     self._load_env_from_settings()

    #     payload = self._collect_settings_payload()

    #     self._append_log(
    #         f"[Settings] Applying... API={self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL}"
    #     )

    #     self._append_log_for_provider()

    #     # Do slow parts in background:
    #     self._push_settings_async(payload)

    def _apply_settings(self):
        # Update docs folder path (UI thread)
        self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        self._append_log(f"[Docs] Using folder: {self.csv_dir}")

        self._load_env_from_settings()

        # Collect payload on UI thread
        # payload = self._collect_settings_payload()

        # Run shared non-freezing pipeline
        self._run_settings_job_async(
            action_name="Apply Settings",
            # payload=payload,
            do_api_reset_first=False,
            show_info_message=None,
        )

    # ---------- Settings reset ----------
    # def _reset_to_defaults1(self):
    #     try:
    #         # Reset in the API first, then mirror locally
    #         self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL
    #         try:
    #             defaults = self.api.reset_settings()
    #             self._append_log(f"[API] Settings reset on: {self.api.base_url}")
    #         except Exception as e:
    #             # Fallback to local defaults if API is unreachable
    #             self._append_log(f"[WARN] API reset failed, using local defaults. Reason: {e}")
    #             defaults = default_settings()

    #         self._set_vars_from_data(loaded=defaults)
    #         '''
    #         # Reset TK variables (Settings tab)
    #         self.qdrant_url.set(defaults["qdrant_url"])
    #         self.collection_prefix.set(defaults["collection_prefix"])
    #         self.topk_retrieve.set(int(defaults["topk_retrieve"]))
    #         self.topk_use.set(int(defaults["topk_use"]))
    #         self.enable_rerank.set(bool(defaults["enable_rerank"]))
    #         self.text_group_lines.set(int(defaults["text_group_lines"]))

    #         # Reset models too (optional but consistent with saved file)
    #         self.embedding_model = defaults["embedding_model"]
    #         self.main_model = defaults["main_model"]
    #         self.translate_model = defaults["translate_model"]

    #         # Reflect in UI combos if built
    #         if hasattr(self, "embedding_combo"):
    #             self.embedding_combo.set(self.embedding_model)
    #         if hasattr(self, "main_combo"):
    #             self.main_combo.set(self.main_model)
    #         if hasattr(self, "translate_combo"):
    #             self.translate_combo.set(self.translate_model)

    #         # Reset prompt templates and docs dir
    #         self.docs_dir_var.set(defaults["docs_dir"])
    #         self.rerank_prompt_var.set(defaults["rerank_prompt_template"])
    #         self.answer_prompt_var.set(defaults["answer_prompt_template"])
    #         self.translate_prompt_var.set(defaults["translate_prompt_template"])
    #         self.enable_auto_translate_var.set(bool(defaults["enable_auto_translate"]))

    #         # Reflect in text widgets if built
    #         if hasattr(self, "rerank_prompt_text"):
    #             self.rerank_prompt_text.delete("1.0", tk.END)
    #             self.rerank_prompt_text.insert("1.0", self.rerank_prompt_var.get())
    #         if hasattr(self, "answer_prompt_text"):
    #             self.answer_prompt_text.delete("1.0", tk.END)
    #             self.answer_prompt_text.insert("1.0", self.answer_prompt_var.get())
    #         if hasattr(self, "translate_prompt_text"):
    #             self.translate_prompt_text.delete("1.0", tk.END)
    #             self.translate_prompt_text.insert("1.0", self.translate_prompt_var.get())

    #         self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
    #         self.csv_dir.mkdir(parents=True, exist_ok=True)
    #         '''

    #         # Apply base url to API client
    #         self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #         # Save immediately
    #         self._save_settings_file()

    #         self._append_log("[Settings] Reset to defaults and saved.")
    #         messagebox.showinfo("Info", "Settings reset to defaults.")
    #     except Exception as e:
    #         self._append_log(f"[ERROR] reset_to_defaults: {e}")
    #         messagebox.showwarning("Warning", f"Reset failed: {e}")

    # def _reset_to_defaults2(self):
    #     self._set_settings_buttons_enabled(False)

    #     self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #     def worker():
    #         try:
    #             try:
    #                 defaults = self.api.reset_settings()  # network → thread
    #                 self._append_log_threadsafe(f"[API] Settings reset on: {self.api.base_url}")
    #             except Exception as e:
    #                 self._append_log_threadsafe(f"[WARN] API reset failed, using local defaults. Reason: {e}")
    #                 defaults = default_settings()

    #             # Apply defaults to UI vars on main thread
    #             def apply_defaults_ui():
    #                 self._set_vars_from_data(loaded=defaults)

    #                 # Save locally
    #                 try:
    #                     payload = self._collect_settings_payload()
    #                     data_for_save = {"api_base_url": self.api_base_url_var.get(), **payload}
    #                     save_settings(self.settings_path, data_for_save)
    #                     self._append_log(f"[Settings] Reset + saved to: {self.settings_path}")
    #                     messagebox.showinfo("Info", "Settings reset to defaults.")
    #                 except Exception as e:
    #                     self._append_log(f"[ERROR] Reset save failed: {e}")
    #                     messagebox.showwarning("Warning", f"Reset save failed: {e}")

    #                 # Re-init Redis safely after UI updated
    #                 self._init_redis_store()

    #             self.root.after(0, apply_defaults_ui)

    #         finally:
    #             self._set_settings_buttons_enabled(True)

    #     threading.Thread(target=worker, daemon=True).start()

    def _reset_to_defaults(self):
        try:
            defaults = default_settings()

            # Update UI vars (fast, UI thread)
            self._set_vars_from_data(loaded=defaults)

            # Ensure docs folder exists
            self.csv_dir = self._resolve_docs_dir(self.docs_dir_var.get())
            self.csv_dir.mkdir(parents=True, exist_ok=True)

            self._load_env_from_settings()

            # payload = self._collect_settings_payload()

            # Run shared non-freezing pipeline
            self._run_settings_job_async(
                action_name="Reset to Defaults",
                # payload=payload,
                do_api_reset_first=True,
                show_info_message="Settings reset to defaults.",
            )

        except Exception as e:
            self._append_log(f"[ERROR] reset_to_defaults: {e}")
            messagebox.showwarning("Warning", f"Reset failed: {e}")

    def _save_settings_file_local_only(self):
        # local-only save (NO API call)
        payload = self._collect_settings_payload()
        data_for_save = {"api_base_url": self.api_base_url_var.get(), **payload}
        save_settings(self.settings_path, data_for_save)
        return payload

    # ---------- Model selection handlers ----------
    def _on_embedding_changed(self, _event):
        self.embedding_model = self.embedding_combo.get()
        self._append_log(f"[Models] Embedding model set to: {self.embedding_model}")

        self.embedding_provider_var.set(OLLAMA_PROVIDER)
        if(self.embedding_model in EMBEDDING_MODELS_GEMINI):
            self.embedding_provider_var.set(GEMINI_PROVIDER)
        if(self.embedding_model in EMBEDDING_MODELS_OPENAI):
                    self.embedding_provider_var.set(OPENAI_PROVIDER)            
        self._append_log_for_provider()

        # try:
        #     self._save_settings_file()
        #     self._append_log("[Settings] _on_embedding_changed  and saved.")
        # except Exception:
        #     pass

        self._run_settings_job_async(action_name="Apply (Embedding model changed)")
    
    def _on_main_changed(self, _event):
        self.main_model = self.main_combo.get()
        self._append_log(f"[Models] Main model set to: {self.main_model}")

        self.main_provider_var.set(OLLAMA_PROVIDER)
        if(self.main_model in CHAT_MODELS_GEMINI):
            self.main_provider_var.set(GEMINI_PROVIDER)
        if(self.main_model in CHAT_MODELS_OPENAI):
            self.main_provider_var.set(OPENAI_PROVIDER)
        self._append_log_for_provider()

        # try:
        #     self._save_settings_file()
        #     self._append_log("[Settings] _on_main_changed  and saved.")
        # except Exception:
        #     pass

        self._run_settings_job_async(action_name="Apply (Main model changed)")


    def _on_translate_changed(self, _event):
        self.translate_model = self.translate_combo.get()
        self._append_log(f"[Models] translate model set to: {self.translate_model}")

        self.translate_provider_var.set(OLLAMA_PROVIDER)
        if(self.translate_model in CHAT_MODELS_GEMINI):
            self.translate_provider_var.set(GEMINI_PROVIDER)
        if(self.translate_model in CHAT_MODELS_OPENAI):
            self.translate_provider_var.set(OPENAI_PROVIDER)
        self._append_log_for_provider()

        # try:
        #     self._save_settings_file()
        #     self._append_log("[Settings] _on_translate_changed  and saved.")
        # except Exception:
        #     pass  
              
        self._run_settings_job_async(action_name="Apply (Translate model changed)")

    def _on_rewrite_changed(self, _event):
        self.rewrite_model = self.rewrite_combo.get()
        self._append_log(f"[Models] rewrite model set to: {self.rewrite_model}")

        self.rewrite_provider_var.set(OLLAMA_PROVIDER)
        if(self.rewrite_model in CHAT_MODELS_GEMINI):
            self.rewrite_provider_var.set(GEMINI_PROVIDER)
        if(self.rewrite_model in CHAT_MODELS_OPENAI):
            self.rewrite_provider_var.set(OPENAI_PROVIDER)
        self._append_log_for_provider()

        # try:
        #     self._save_settings_file()
        #     self._append_log("[Settings] _on_translate_changed  and saved.")
        # except Exception:
        #     pass  
              
        self._run_settings_job_async(action_name="Apply (Rewrite model changed)")

    # ---------- Worker thread wrappers ----------
    def _create_sample_csvs_threaded(self):
        threading.Thread(target=self._create_sample_csvs, daemon=True).start()

    def _confirm_and_build_index(self):
        proceed = messagebox.askyesno(
            "Confirm Index Build",
            "This will (re)build the index and may overwrite existing data.\n\n"
            "Do you want to continue?"
        )
        if not proceed:
            self._append_log("[Index] Build canceled by user.")
            return

        self._build_index_threaded()

    def _build_index_threaded(self):
        threading.Thread(target=self._build_index, daemon=True).start()

    def _ping_redis(self):
        # Redis is owned by the API. Here we just check API health.
        try:
            self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL
            st = self.api.health()
            messagebox.showinfo("Info", f"API is reachable ({self.api.base_url}).\nStatus: {st.get('status', 'ok')}\n\nRedis connectivity is managed by the API startup logs.")
        except Exception as e:
            messagebox.showwarning("Warning", f"API not reachable at {self.api.base_url_var.get()}\n{e}")

    def _ping_qdrant_threaded(self):
            threading.Thread(target=self._ping_qdrant, daemon=True).start()

    def _run_query_threaded(self):
        threading.Thread(target=self._run_query, daemon=True).start()

    def _run_query_stream_threaded(self):
        threading.Thread(target=self._run_query_stream, daemon=True).start()

    # ---------- Workers ----------
    def _create_sample_csvs(self):
        self._ui_put("title", APP_TITLE + " : create_sample_csvs ...")
        try:
            self.csv_dir.mkdir(parents=True, exist_ok=True)

            customer_data = [
                {"name": "Alice Johnson", "orders": "Laptop, Mouse", "description": "Customer interested in tech gadgets"},
                {"name": "Bob Smith", "orders": "Keyboard, Monitor", "description": "Customer upgrading home office"},
                {"name": "Charlie Davis", "orders": "Smartphone, Tablet", "description": "Customer seeking mobile devices"},
                {"name": "Diana Garcia", "orders": "Headphones, Speakers", "description": "Customer focused on audio equipment"},
            ]
            pd.DataFrame(customer_data).to_csv(self.csv_dir / "customer_data.csv", index=False)

            medical_data = [
                {"ActivityCode": "00100", "AcceptedDiagnosis": "C07, C08.0, C08.1, C08.9, C79.89, C79.9", "Rule": "MedicalNecessity"},
                {"ActivityCode": "00102", "AcceptedDiagnosis": "Q36.0, Q36.1, Q36.9, Q37.0, Q37.1, Q37.2", "Rule": "MedicalNecessity"},
                {"ActivityCode": "00103", "AcceptedDiagnosis": "H02.121, H02.122, H02.123, H02.124", "Rule": "VPSActivityFound"},
                {"ActivityCode": "00104", "AcceptedDiagnosis": "H02.131, H02.132, H02.133, H02.134", "Rule": "VPSActivityFound"},
            ]
            pd.DataFrame(medical_data).to_csv(self.csv_dir / "medical_rules.csv", index=False)

            self._ui_put("log", f"[Data] Sample CSVs created in: {self.csv_dir}")
        except Exception as e:
            self._ui_put("log", f"[ERROR] create_sample_csvs: {e}")
        finally:
            self._ui_put("title", APP_TITLE)

    # def _ping_qdrant(self):
    #     self._ui_put("title", APP_TITLE + " : ping_qdrant ...")
    #     try:            
    #         # simple ping: list collections
    #         cols = self.engine.client.get_collections()
    #         self._ui_put("log", f"[Qdrant] Connected OK, Collections: {len(cols.collections)} , {self.engine.collection_name}")
    #         self._ui_put("info", f"Qdrant is reachable, Collections: {len(cols.collections)}, {self.engine.collection_name}")
    #     except Exception as e:
    #         self._ui_put("log", f"[ERROR] Qdrant ping failed: {e}")
    #         self._ui_put("warn", f"Qdrant not reachable at {self.qdrant_url.get()}\nStart Qdrant and try again.")
    #     finally:
    #         self._ui_put("title", APP_TITLE)

    def _ping_qdrant(self):
        self._ui_put("title", APP_TITLE + " : ping_qdrant ...")
        try:
            self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL
            ping = self.api.qdrantWithInfo()

            msg = ping.get("collections_info", [])


            self._ui_put("log", msg.replace("\n", " | "))
            self._ui_put("info", msg)

        except Exception as e:
            self._ui_put("log", f"[ERROR] Qdrant ping failed: {e}")
            self._ui_put("warn", f"Qdrant/API not reachable.\nAPI: {self.api_base_url_var.get()}\n{e}")
        finally:
            self._ui_put("title", APP_TITLE)

    # def _ping_qdrant1(self):
    #     self._ui_put("title", APP_TITLE + " : ping_qdrant ...")
    #     try:
    #         self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL
    #         ping = self.api.ping_qdrant()
    #         cols = self.api.list_collections()
    #         latest = self.api.latest_collection()

    #         collections = cols.get("collections", [])
    #         msg = (
    #             f"[Qdrant] Connected OK (via API)\n"
    #             f"API: {self.api.base_url}\n"
    #             f"Collections: {len(collections)}\n"
    #             f"Latest Collection: {latest.get('latest', '')}"
    #         )

    #         self._ui_put("log", msg.replace("\n", " | "))
    #         self._ui_put("info", msg)

    #     except Exception as e:
    #         self._ui_put("log", f"[ERROR] Qdrant ping failed: {e}")
    #         self._ui_put("warn", f"Qdrant/API not reachable.\nAPI: {self.api_base_url_var.get()}\n{e}")
    #     finally:
    #         self._ui_put("title", APP_TITLE)

    def _build_index(self):
        self._ui_put("title", APP_TITLE + " : build_index (Qdrant) ...")
        try:
            self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL
            docs_dir = str(self.csv_dir)
            resp = self.api.build_index(
                docs_dir=docs_dir,
                # txt_chunk_chars=900,
                # txt_overlap=120,
                group_lines=int(self.text_group_lines_var.get()),
                batch_size=int(self.batch_size_var.get()),
                txt_chunk_chars=int(self.txt_chunk_chars_var.get()),
                txt_overlap=int(self.txt_overlap_var.get()),
                is_paragraph_enable=bool(self.is_paragraph_enable.get()),
                paragraph_end_str_var=self.paragraph_end_str_var.get(),
                include_marker_var=bool(self.include_marker_var.get()),
                marker_contains_var=bool(self.marker_contains_var.get()),                
            )
            upserted = int(resp.get("upserted", 0) or 0)
            collection = resp.get("collection", "")
            if upserted == 0:
                self._ui_put("log", "[Index] No chunks found in docs folder.")
            else:
                self._ui_put("log", f"[Index] Upserted {upserted} chunks into: {collection}")
        except Exception as e:
            self._ui_put("log", f"[ERROR] build_index: {e}")
            self._ui_put("warn", f"Index build failed. Check API/Qdrant/provider are running.\nAPI: {self.api.base_url}\n{e}")
        finally:
            self._ui_put("title", APP_TITLE)

    # def _run_query1(self):
    #     query = self.query_text.get("1.0", tk.END).strip()
    #     if not query:
    #         self._ui_put("warn", "Please enter a query.")
    #         return

    #     self._ui_put("title", APP_TITLE + " : run_query ...")
    #     try:
    #         self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #         topk_retrieve = int(self.topk_retrieve.get())
    #         topk_use = int(self.topk_use.get())
    #         enable_rerank = bool(self.enable_rerank.get())

    #         # original_query = query
    #         payload = self.api.query(
    #             query=query,
    #             topk_retrieve=topk_retrieve,
    #             topk_use=topk_use,
    #             enable_rerank=enable_rerank,
    #             app_id=self.app_id_var.get(),
    #             session_id=self.session_id_var.get(),
    #             user_id=self.user_id_var.get(),
    #             history_turns=int(self.history_turns_var.get()),
    #             history_max_turns=int(self.history_max_turns_var.get()),
    #             history_ttl_seconds=int(self.history_ttl_seconds_var.get()),
    #         )

    #         result = payload.get("result", {}) or {}
    #         hits = result.get("hits", []) or []
    #         selected = result.get("selected", []) or []
    #         context = result.get("context", "") or ""
    #         answer = result.get("answer", "") or ""
    #         latency = float(result.get("latency", 0.0) or 0.0)
    #         collection = result.get("collection", "") or ""
    #         history_used = int(payload.get("history_used", 0) or 0)
    #         query_for_display = payload.get("query") or query

    #         # Build a clean, production-style report   orginal_query if query != orginal_query else c
    #         lines = []
    #         # lines.append(f"Query: {query} {'' if query == orginal_query else f'/n(modified from original:/n {orginal_query})'}")
    #         # lines.append(
    #         #     f"Query: {query}" 
    #         #     f"{'' if query == orginal_query else f'\n(modified from original:\n{orginal_query})'}"
    #         # )
    #         lines.append(str(query_for_display))
    #         lines.append("")
    #         lines.append("Answer:")
    #         lines.append(answer)
    #         lines.append("")            
    #         lines.append(f"Collection: {collection}")
    #         lines.append(f"Provider: main={self.main_provider_var.get()} | embedding={self.embedding_provider_var.get()} | translate={self.translate_provider_var.get()} | rewrite={self.rewrite_provider_var.get()}")
    #         lines.append(f"Models: main={self.main_model} | embedding={self.embedding_model} | translate={self.translate_model} | rewrite={self.rewrite_model}")
    #         lines.append(f"structured_csv: enable_structured_csv_lookup={payload.get('enable_structured_csv_lookup', False)}, enable_exact_filter_first= {payload.get('enable_exact_filter_first', False)}")
    #         lines.append(f"enable_rewrite_query: {payload.get('enable_rewrite', False)}")
    #         lines.append(f"rewrite_query: {payload.get('rewrite_query', '')}")
    #         lines.append(f"Retrieve top_k={topk_retrieve} | Use top_k={topk_use} | Rerank={enable_rerank}")
    #         lines.append(f"Ids: App_id={self.app_id_var.get()} | Session_id={self.session_id_var.get()} | User_id={self.user_id_var.get()}")
    #         lines.append(f"Latency: {latency:.3f} seconds")
    #         lines.append("")
    #         lines.append("Selected Context:")
    #         lines.append(context or "(empty)")
    #         lines.append("")
    #         lines.append("history_block: From Redis History Store : for rewrite prompt context")
    #         lines.append(f"(managed by API/Redis; turns used in prompt: {history_used})")
    #         if(payload.get("needs_history", False)):
    #             lines.append(payload.get("history_block", ""))
    #         else:
    #             lines.append("(not_need_history)")
    #         # lines.append("")            
    #         # lines.append("Answer:")
    #         # lines.append(answer)

    #         # Show all hits in logs for debugging
    #         self._ui_put("log", "\n---\n".join([
    #             f"[Query] {query}",
    #             f"[RAG] via API={self.api.base_url} collection={collection} retrieve={topk_retrieve} use={topk_use} rerank={enable_rerank}",
    #             f"[RAG] selected_indices={selected}",
    #             f"[RAG] hits_count={len(hits)} latency={latency:.3f}s history_used={history_used}",
    #         ]))

    #         self._ui_put("results", "\n".join(lines))

    #     except Exception as e:
    #         self._ui_put("log", f"[ERROR] run_query: {e}")
    #         self._ui_put("warn", f"Query failed: {e}")
    #     finally:
    #         self._ui_put("title", APP_TITLE)

    # def _run_query_stream(self):
    #     query = self.query_text.get("1.0", tk.END).strip()
    #     if not query:
    #         self._ui_put("warn", "Please enter a query.")
    #         return

    #     self._ui_put("title", APP_TITLE + " : run_query_stream ...")
    #     try:
    #         self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #         topk_retrieve = int(self.topk_retrieve.get())
    #         topk_use = int(self.topk_use.get())
    #         enable_rerank = bool(self.enable_rerank.get())

    #         # show user message same as normal query
    #         self._ui_put("chat_append", {"role": "user", "text": query})
    #         self._ui_put("query_clear")

    #         # streaming begins
    #         started = False
    #         answer_parts = []
    #         final_payload = None

    #         for ev, data in self.api.query_stream(
    #             query=query,
    #             topk_retrieve=topk_retrieve,
    #             topk_use=topk_use,
    #             enable_rerank=enable_rerank,
    #             app_id=self.app_id_var.get(),
    #             session_id=self.session_id_var.get(),
    #             user_id=self.user_id_var.get(),
    #             history_turns=int(self.history_turns_var.get()),
    #             history_max_turns=int(self.history_max_turns_var.get()),
    #             history_ttl_seconds=int(self.history_ttl_seconds_var.get()),
    #         ):
    #             self._ui_put("log", f"[Stream] event={ev}")  # proof
    #             if ev == "token":
    #                 if not started:
    #                     started = True
    #                     self._ui_put("chat_stream_begin", None)
    #                 t = data.get("t", "") if isinstance(data, dict) else str(data)
    #                 if t:
    #                     answer_parts.append(t)
    #                     self._ui_put("chat_stream_chunk", t)

    #                     # # break into smaller UI chunks for smoother typing feel
    #                     # step = 2  # try 1..5 chars; 2 is a good start
    #                     # for i in range(0, len(t), step):
    #                     #     self._ui_put("chat_stream_chunk", t[i:i+step])
    #                     #     time.sleep(0.01)  # tiny delay so user sees streaming                        

    #                     # step = 20  # 10..30 is safe
    #                     # for i in range(0, len(t), step):
    #                     #     self._ui_put("chat_stream_chunk", t[i:i+step])

    #             elif ev == "done":
    #                 final_payload = data
    #                 break

    #         if started:
    #             self._ui_put("chat_stream_end", None)

    #         # Build results/logs similar to _run_query()
    #         if final_payload is None:
    #             answerStr = "".join(answer_parts)
    #             self._ui_put("log", "[Stream] done event not received (connection closed early).")
    #             self._ui_put("chat_append", {"role": "assistant", "text": answerStr})
    #             return

    #         result = final_payload.get("result", {}) or {}
    #         hits = result.get("hits", []) or []
    #         selected = result.get("selected", []) or []
    #         context = result.get("context", "") or ""
    #         answer = result.get("answer", "") or "".join(answer_parts)
    #         latency = float(result.get("latency", 0.0) or 0.0)
    #         collection = result.get("collection", "") or ""
    #         history_used = int(final_payload.get("history_used", 0) or 0)
    #         history_rewrite_used = int(final_payload.get("history_rewrite_used", 0) or 0)
    #         query_for_display = final_payload.get("query") or query

    #         lines = []
    #         lines.append(str(query_for_display))
    #         lines.append("")
    #         lines.append("Answer:")
    #         lines.append(answer)
    #         lines.append("")
    #         lines.append(f"Collection: {collection}")
    #         lines.append(f"Provider: main={self.main_provider_var.get()} | embedding={self.embedding_provider_var.get()} | translate={self.translate_provider_var.get()} | rewrite={self.rewrite_provider_var.get()}")
    #         lines.append(f"Models: main={self.main_model} | embedding={self.embedding_model} | translate={self.translate_model} | rewrite={self.rewrite_model}")
    #         lines.append(f"Structured_csv: enable_structured_csv_lookup={final_payload.get('enable_structured_csv_lookup', False)}, enable_exact_filter_first= {final_payload.get('enable_exact_filter_first', False)}")
    #         lines.append(f"Enable_Rewrite_Query: {final_payload.get('enable_rewrite', False)}")
    #         lines.append(f"Rewrite_Query: {final_payload.get('rewrite_query', '')}")
    #         lines.append(f"Retrieve top_k={topk_retrieve} | Use top_k={topk_use} | Rerank={enable_rerank}")
    #         lines.append(f"Ids: App_id={self.app_id_var.get()} | Session_id={self.session_id_var.get()} | User_id={self.user_id_var.get()}")
    #         lines.append(f"Latency: {latency:.3f} seconds")
    #         lines.append("")
    #         lines.append("Selected Context:")
    #         lines.append(context or "(empty)")
    #         lines.append("")
    #         lines.append("History_Block: From Redis History Store : for rewrite prompt context")
    #         lines.append(f"(Managed by API/Redis; turns used in prompt: {history_used})")
    #         if final_payload.get("needs_history", False):
    #             lines.append(final_payload.get("history_block", ""))
    #             lines.append("")
    #             lines.append(f"(history_rewrite_block; turns used in prompt: {history_rewrite_used})")
    #             lines.append(final_payload.get("history_rewrite_block", ""))
    #         else:
    #             lines.append("(not_need_history)")

    #         self._ui_put("log", "\n---\n".join([
    #             f"[Query(Stream)] {query}",
    #             f"[RAG] via API={self.api.base_url} collection={collection} retrieve={topk_retrieve} use={topk_use} rerank={enable_rerank}",
    #             f"[RAG] selected_indices={selected}",
    #             f"[RAG] hits_count={len(hits)} latency={latency:.3f}s history_used={history_used}",
    #         ]))

    #         self._ui_put("results", "\n".join(lines))

    #     except Exception as e:
    #         self._ui_put("log", f"[ERROR] run_query_stream: {e}")
    #         self._ui_put("warn", f"Streaming query failed: {e}")
    #     finally:
    #         self._ui_put("title", APP_TITLE)

    # def _run_query(self):
    #     query = self.query_text.get("1.0", tk.END).strip()
    #     if not query:
    #         self._ui_put("warn", "Please enter a query.")
    #         return

    #     self._ui_put("title", APP_TITLE + " : run_query ...")
    #     try:
    #         self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

    #         topk_retrieve = int(self.topk_retrieve.get())
    #         topk_use = int(self.topk_use.get())
    #         enable_rerank = bool(self.enable_rerank.get())

    #         # Chat-like view in Query tab
    #         self._ui_put("chat_append", {"role": "user", "text": query})
    #         self._ui_put("query_clear")

    #         # original_query = query
    #         payload = self.api.query(
    #             query=query,
    #             topk_retrieve=topk_retrieve,
    #             topk_use=topk_use,
    #             enable_rerank=enable_rerank,
    #             app_id=self.app_id_var.get(),
    #             session_id=self.session_id_var.get(),
    #             user_id=self.user_id_var.get(),
    #             history_turns=int(self.history_turns_var.get()),
    #             history_max_turns=int(self.history_max_turns_var.get()),
    #             history_ttl_seconds=int(self.history_ttl_seconds_var.get()),
    #         )

    #         result = payload.get("result", {}) or {}
    #         hits = result.get("hits", []) or []
    #         selected = result.get("selected", []) or []
    #         context = result.get("context", "") or ""
    #         answer = result.get("answer", "") or ""
    #         latency = float(result.get("latency", 0.0) or 0.0)
    #         collection = result.get("collection", "") or ""
    #         history_used = int(payload.get("history_used", 0) or 0)
    #         history_rewrite_used = int(payload.get("history_rewrite_used", 0) or 0)
    #         query_for_display = payload.get("query") or query

    #         # Build a clean, production-style report   orginal_query if query != orginal_query else c
    #         lines = []
    #         # lines.append(f"Query: {query} {'' if query == orginal_query else f'/n(modified from original:/n {orginal_query})'}")
    #         # lines.append(
    #         #     f"Query: {query}" 
    #         #     f"{'' if query == orginal_query else f'\n(modified from original:\n{orginal_query})'}"
    #         # )
    #         lines.append(str(query_for_display))
    #         lines.append("")
    #         lines.append("Answer:")
    #         lines.append(answer)
    #         lines.append("")            
    #         lines.append(f"Collection: {collection}")
    #         lines.append(f"Provider: main={self.main_provider_var.get()} | embedding={self.embedding_provider_var.get()} | translate={self.translate_provider_var.get()} | rewrite={self.rewrite_provider_var.get()}")
    #         lines.append(f"Models: main={self.main_model} | embedding={self.embedding_model} | translate={self.translate_model} | rewrite={self.rewrite_model}")
    #         lines.append(f"Structured_csv: enable_structured_csv_lookup={payload.get('enable_structured_csv_lookup', False)}, enable_exact_filter_first= {payload.get('enable_exact_filter_first', False)}")
    #         lines.append(f"Enable_Rewrite_Query: {payload.get('enable_rewrite', False)}")
    #         lines.append(f"Rewrite_Query: {payload.get('rewrite_query', '')}")
    #         lines.append(f"Retrieve top_k={topk_retrieve} | Use top_k={topk_use} | Rerank={enable_rerank}")
    #         lines.append(f"Ids: App_id={self.app_id_var.get()} | Session_id={self.session_id_var.get()} | User_id={self.user_id_var.get()}")
    #         lines.append(f"Latency: {latency:.3f} seconds")
    #         lines.append("")
    #         lines.append("Selected Context:")
    #         lines.append(context or "(empty)")
    #         lines.append("")
    #         lines.append("History_Block: From Redis History Store : for rewrite prompt context")
    #         lines.append(f"(Managed by API/Redis; turns used in prompt: {history_used})")
    #         if(payload.get("needs_history", False)):
    #             lines.append(payload.get("history_block", ""))
    #             lines.append("")                
    #             lines.append(f"(history_rewrite_block; turns used in prompt: {history_rewrite_used})")
    #             lines.append(payload.get("history_rewrite_block", ""))
    #         else:
    #             lines.append("(not_need_history)")
    #         # lines.append("")            
    #         # lines.append("Answer:")
    #         # lines.append(answer)

    #         # Show all hits in logs for debugging
    #         self._ui_put("log", "\n---\n".join([
    #             f"[Query] {query}",
    #             f"[RAG] via API={self.api.base_url} collection={collection} retrieve={topk_retrieve} use={topk_use} rerank={enable_rerank}",
    #             f"[RAG] selected_indices={selected}",
    #             f"[RAG] hits_count={len(hits)} latency={latency:.3f}s history_used={history_used}",
    #         ]))
    #         # Also append answer to chat view
    #         self._ui_put("chat_append", {"role": "assistant", "text": answer})

    #         self._ui_put("results", "\n".join(lines))

    #     except Exception as e:
    #         self._ui_put("log", f"[ERROR] run_query: {e}")
    #         self._ui_put("warn", f"Query failed: {e}")
    #     finally:
    #         self._ui_put("title", APP_TITLE)


# =========================
# Shared helpers (add these inside your GUI class, e.g. RagGuiApp)
# =========================

    def _get_query_inputs(self):
        query = self.query_text.get("1.0", tk.END).strip()
        if not query:
            raise ValueError("Please enter a query.")

        self.api.base_url = self.api_base_url_var.get().strip() or DEFAULT_API_BASE_URL

        topk_retrieve = int(self.topk_retrieve.get())
        topk_use = int(self.topk_use.get())
        enable_rerank = bool(self.enable_rerank.get())

        ids = {
            "app_id": self.app_id_var.get(),
            "session_id": self.session_id_var.get(),
            "user_id": self.user_id_var.get(),
        }

        history = {
            "history_turns": int(self.history_turns_var.get()),
            "history_max_turns": int(self.history_max_turns_var.get()),
            "history_ttl_seconds": int(self.history_ttl_seconds_var.get()),
        }

        return query, topk_retrieve, topk_use, enable_rerank, ids, history


    def _start_query_ui(self, title_suffix: str, query: str):
        self._ui_put("title", f"{APP_TITLE} : {title_suffix} ...")
        self._ui_put("chat_append", {"role": "user", "text": query})
        self._ui_put("query_clear")


    def _extract_payload_fields(self, payload: dict, fallback_query: str, fallback_answer: str):
        result = payload.get("result", {}) or {}
        hits = result.get("hits", []) or []
        selected = result.get("selected", []) or []
        context = result.get("context", "") or ""
        answer = result.get("answer", "") or fallback_answer
        latency = float(result.get("latency", 0.0) or 0.0)
        collection = result.get("collection", "") or ""
        history_used = int(payload.get("history_used", 0) or 0)
        history_rewrite_used = int(payload.get("history_rewrite_used", 0) or 0)
        query_for_display = payload.get("query") or fallback_query

        return {
            "result": result,
            "hits": hits,
            "selected": selected,
            "context": context,
            "answer": answer,
            "latency": latency,
            "collection": collection,
            "history_used": history_used,
            "history_rewrite_used": history_rewrite_used,
            "query_for_display": query_for_display,
            "needs_history": bool(payload.get("needs_history", False)),
            "history_block": payload.get("history_block", ""),
            "history_rewrite_block": payload.get("history_rewrite_block", ""),
            "enable_structured_csv_lookup": payload.get("enable_structured_csv_lookup", False),
            "enable_exact_filter_first": payload.get("enable_exact_filter_first", False),
            "enable_qdrant_hybrid_search_csv": payload.get("enable_qdrant_hybrid_search_csv", False),
            "enable_rewrite": payload.get("enable_rewrite", False),
            "rewrite_query": payload.get("rewrite_query", ""),
        }

    def _get_nested(self, data, path, default=None):
        """
        Access a nested dictionary value using a dot-separated string.
        Example: get_nested(fields, 'result.enable_qdrant_hybrid_search_csv_Dense_only')
        """
        keys = path.split('.')
        for key in keys:
            if isinstance(data, dict):
                data = data.get(key, default)
            else:
                return default
        return data

    def _build_results_report_lines(
        self,
        *,
        fields: dict,
        topk_retrieve: int,
        topk_use: int,
        enable_rerank: bool,
        ids: dict,
    ):
        lines = []
        lines.append(str(fields["query_for_display"]))
        lines.append("")
        lines.append("Answer:")
        lines.append(fields["answer"])
        lines.append("")
        lines.append(f"Collection: {fields['collection']}")
        lines.append(
            f"Provider: main={self.main_provider_var.get()} | embedding={self.embedding_provider_var.get()} "
            f"| translate={self.translate_provider_var.get()} | rewrite={self.rewrite_provider_var.get()}"
        )
        lines.append(
            f"Models: main={self.main_model} | embedding={self.embedding_model} "
            f"| translate={self.translate_model} | rewrite={self.rewrite_model}"
        )
        lines.append(
            f"Structured_csv: enable_structured_csv_lookup={fields['enable_structured_csv_lookup']}, "
            f"enable_exact_filter_first= {fields['enable_exact_filter_first']}, "
            f"enable_qdrant_hybrid_search_csv={fields.get('enable_qdrant_hybrid_search_csv', False)}, "
            f"enable_qdrant_hybrid_search_csv_Dense_only={self._get_nested(fields, 'result.enable_qdrant_hybrid_search_csv_Dense_only', False)}"
        ) # get_nested(fields, 'result.enable_qdrant_hybrid_search_csv_Dense_only', False)
        lines.append(f"Enable_Rewrite_Query: {fields['enable_rewrite']}")
        lines.append(f"Rewrite_Query: {fields['rewrite_query']}")
        lines.append(f"Retrieve top_k={topk_retrieve} | Use top_k={topk_use} | Rerank={enable_rerank}")
        lines.append(
            f"Ids: App_id={ids['app_id']} | Session_id={ids['session_id']} | User_id={ids['user_id']}"
        )
        lines.append(f"Latency: {fields['latency']:.3f} seconds")
        lines.append("")
        lines.append("Selected Context:")
        lines.append(fields["context"] or "(empty)")
        lines.append("")
        lines.append("History_Block: From Redis History Store : for rewrite prompt context")
        lines.append(f"(Managed by API/Redis; turns used in prompt: {fields['history_used']})")

        if fields["needs_history"]:
            lines.append(fields["history_block"])
            lines.append("")
            lines.append(f"(history_rewrite_block; turns used in prompt: {fields['history_rewrite_used']})")
            lines.append(fields["history_rewrite_block"])
        else:
            lines.append("(not_need_history)")

        return lines


    def _log_rag_summary(
        self,
        *,
        mode: str,
        query: str,
        collection: str,
        topk_retrieve: int,
        topk_use: int,
        enable_rerank: bool,
        selected: list,
        hits_count: int,
        latency: float,
        history_used: int,
    ):
        self._ui_put(
            "log",
            "\n---\n".join(
                [
                    f"[Query({mode})] {query}",
                    f"[RAG] via API={self.api.base_url} collection={collection} retrieve={topk_retrieve} use={topk_use} rerank={enable_rerank}",
                    f"[RAG] selected_indices={selected}",
                    f"[RAG] hits_count={hits_count} latency={latency:.3f}s history_used={history_used}",
                ]
            ),
        )


    # def _finish_query_ui_ok(self, *, fields: dict, topk_retrieve: int, topk_use: int, enable_rerank: bool, ids: dict, mode: str):
    #     # assistant message
    #     self._ui_put("chat_append", {"role": "assistant", "text": fields["answer"]})

    #     # logs + results
    #     self._log_rag_summary(
    #         mode=mode,
    #         query=str(fields["query_for_display"]),
    #         collection=str(fields["collection"]),
    #         topk_retrieve=topk_retrieve,
    #         topk_use=topk_use,
    #         enable_rerank=enable_rerank,
    #         selected=fields["selected"],
    #         hits_count=len(fields["hits"]),
    #         latency=fields["latency"],
    #         history_used=fields["history_used"],
    #     )

    #     lines = self._build_results_report_lines(
    #         fields=fields,
    #         topk_retrieve=topk_retrieve,
    #         topk_use=topk_use,
    #         enable_rerank=enable_rerank,
    #         ids=ids,
    #     )
    #     self._ui_put("results", "\n".join(lines))

    def _finish_query_ui_ok(
        self,
        *,
        fields: dict,
        topk_retrieve: int,
        topk_use: int,
        enable_rerank: bool,
        ids: dict,
        mode: str,
        append_chat_answer: bool = True,
    ):
        # For streaming mode, the answer is already printed token-by-token
        if append_chat_answer:
            self._ui_put("chat_append", {"role": "assistant", "text": fields["answer"]})

        self._log_rag_summary(
            mode=mode,
            query=str(fields["query_for_display"]),
            collection=str(fields["collection"]),
            topk_retrieve=topk_retrieve,
            topk_use=topk_use,
            enable_rerank=enable_rerank,
            selected=fields["selected"],
            hits_count=len(fields["hits"]),
            latency=fields["latency"],
            history_used=fields["history_used"],
        )

        lines = self._build_results_report_lines(
            fields=fields,
            topk_retrieve=topk_retrieve,
            topk_use=topk_use,
            enable_rerank=enable_rerank,
            ids=ids,
        )
        self._ui_put("results", "\n".join(lines))

    # =========================
    # Refactored endpoints (methods)
    # =========================

    def _run_query(self):
        try:
            query, topk_retrieve, topk_use, enable_rerank, ids, history = self._get_query_inputs()
        except Exception as e:
            self._ui_put("warn", str(e))
            return

        self._start_query_ui("run_query", query)

        try:
            payload = self.api.query(
                query=query,
                topk_retrieve=topk_retrieve,
                topk_use=topk_use,
                enable_rerank=enable_rerank,
                app_id=ids["app_id"],
                session_id=ids["session_id"],
                user_id=ids["user_id"],
                history_turns=history["history_turns"],
                history_max_turns=history["history_max_turns"],
                history_ttl_seconds=history["history_ttl_seconds"],
            )

            fields = self._extract_payload_fields(payload, fallback_query=query, fallback_answer="")
            self._finish_query_ui_ok(
                fields=fields,
                topk_retrieve=topk_retrieve,
                topk_use=topk_use,
                enable_rerank=enable_rerank,
                ids=ids,
                mode="Sync",
            )

        except Exception as e:
            self._ui_put("log", f"[ERROR] run_query: {e}")
            self._ui_put("warn", f"Query failed: {e}")
        finally:
            self._ui_put("title", APP_TITLE)


    def _run_query_stream(self):
        try:
            query, topk_retrieve, topk_use, enable_rerank, ids, history = self._get_query_inputs()
        except Exception as e:
            self._ui_put("warn", str(e))
            return

        self._start_query_ui("run_query_stream", query)

        try:
            started = False
            answer_parts = []
            final_payload = None

            for ev, data in self.api.query_stream(
                query=query,
                topk_retrieve=topk_retrieve,
                topk_use=topk_use,
                enable_rerank=enable_rerank,
                app_id=ids["app_id"],
                session_id=ids["session_id"],
                user_id=ids["user_id"],
                history_turns=history["history_turns"],
                history_max_turns=history["history_max_turns"],
                history_ttl_seconds=history["history_ttl_seconds"],
            ):
                self._ui_put("log", f"[Stream] event={ev}")

                if ev == "token":
                    if not started:
                        started = True
                        self._ui_put("chat_stream_begin", None)

                    t = data.get("t", "") if isinstance(data, dict) else str(data)
                    if t:
                        answer_parts.append(t)
                        self._ui_put("chat_stream_chunk", t)

                elif ev == "done":
                    final_payload = data
                    break

            if started:
                self._ui_put("chat_stream_end", None)

            if final_payload is None:
                answerStr = "".join(answer_parts)
                self._ui_put("log", "[Stream] done event not received (connection closed early).")
                self._ui_put("chat_append", {"role": "assistant", "text": answerStr})
                return

            fields = self._extract_payload_fields(
                final_payload,
                fallback_query=query,
                fallback_answer="".join(answer_parts),
            )

            # self._finish_query_ui_ok(
            #     fields=fields,
            #     topk_retrieve=topk_retrieve,
            #     topk_use=topk_use,
            #     enable_rerank=enable_rerank,
            #     ids=ids,
            #     mode="Stream",
            # )

            self._finish_query_ui_ok(
                fields=fields,
                topk_retrieve=topk_retrieve,
                topk_use=topk_use,
                enable_rerank=enable_rerank,
                ids=ids,
                mode="Stream",
                append_chat_answer=False,   # IMPORTANT
            )

        except Exception as e:
            self._ui_put("log", f"[ERROR] run_query_stream: {e}")
            self._ui_put("warn", f"Streaming query failed: {e}")
        finally:
            self._ui_put("title", APP_TITLE)

def run() -> None:
    root = tk.Tk()
    RAGAppGUI(root)
    root.mainloop()
