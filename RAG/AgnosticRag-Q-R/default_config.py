import os
import sys
from pathlib import Path
from typing import Any, Dict

from models_config import DEFAULT_MODEL, EMBEDDING_MODEL


# OLLAMA = "ollama"
# OPENAI = "openai"
# GEMINI = "gemini"
# ALL_PROVIDERS = [OLLAMA, OPENAI, GEMINI]

RAG_DATA_0_FOLDER_NAME = "rag_data"
RAG_DATA_1_FOLDER_NAME = "my_csvs"
RAG_DATA_2_FOLDER_NAME = "docs"

# Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = str(
    #Path(RAG_DATA_0_FOLDER_NAME) / RAG_DATA_1_FOLDER_NAME / RAG_DATA_2_FOLDER_NAME
    Path(__file__).resolve().parent / Path(RAG_DATA_0_FOLDER_NAME) / RAG_DATA_1_FOLDER_NAME / RAG_DATA_2_FOLDER_NAME
)
print(f"DEFAULT_DOCS_DIR: 1 {DEFAULT_DOCS_DIR}")

DEFAULT_REDIS_STORE = "redis_store"
DEFAULT_REDIS_PREFIX = "rag"

REDIS_ATTR_PREFIX = "_redis_store_attr_"
REDIS_REBUILD_KEYS = {"redis_store", "redis_prefix", "redis_url"}


OLLAMA_PROVIDER = "ollama"
GEMINI_PROVIDER = "gemini"
OPENAI_PROVIDER = "openai"
ALL_PROVIDERS = [OLLAMA_PROVIDER, GEMINI_PROVIDER, OPENAI_PROVIDER]
DEFAULT_PROVIDER = OLLAMA_PROVIDER

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_API_KEY = ""
DEFAULT_COLLECTION_PREFIX = "csv_rag"

DEFAULT_TOPK_RETRIEVE = 10
DEFAULT_TOPK_USE = 3
DEFAULT_ENABLE_RERANK = False
DEFAULT_TEXT_GROUP_LINES = 1

DEFAULT_API_BASE_URL = os.getenv("RAG_API_BASE_URL", "http://localhost:8000")


DEFAULT_TXT_CHUNK_CHARS = 900
DEFAULT_TXT_OVERLAP = 120
DEFAULT_BATCH_SIZE = 64

# DEFAULT_TXT_CHUNK_CHARS = 1000
# DEFAULT_TXT_OVERLAP = 150
# DEFAULT_BATCH_SIZE = 64

# DEFAULT_HISTORY_MAX_TURNS = 10
# DEFAULT_HISTORY_TTL_SECONDS = 3600

# Case 1: Store fields for debugging/analytics, but keep semantic search
    # enable_payload_fields=true
    # enable_exact_filter_first=false
# Case 2 (your case): Database-like exact behavior + semantic fallback
    # enable_payload_fields=true
    # enable_exact_filter_first=true
# Case 3: Pure semantic
    # both false

# ENABLE_QDRANT_HYBRID_SEARCH_CSV = False  # True to enable Qdrant hybrid search (BM25 sparse + dense) for CSV queries/index
ENABLE_QDRANT_HYBRID_SEARCH_CSV = False  # True to enable hybrid search (vector + payload filter)

# For Qdrant engine : csv row to payload fields
ENABLE_STRUCTURED_CSV_LOOKUP = False  # True to store CSV fields in payload
ENABLE_EXACT_FILTER_FIRST = False # True to do exact filter search first (in search query)
# ENABLE_STRUCTURED_CSV_LOOKUP = ENABLE_PAYLOAD_FIELDS

DEFAULT_REDIS_URL = "redis://localhost:6381" #6379
DEFAULT_HISTORY_TURNS = 5

## Number of recent turns to include for query-rewrite step.
## Must always be <= history_turns.
DEFAULT_HISTORY_REWRITE_TURNS = DEFAULT_HISTORY_TURNS - 3

DEFAULT_APP_ID = "rag_api"
DEFAULT_SESSION_ID = "default"
DEFAULT_USER_ID = "local_user"
DEFAULT_HISTORY_MAX_TURNS = 2000          # how many turns to keep in Redis per session
DEFAULT_HISTORY_TTL_SECONDS = 7 * 24 * 3600  # expire history after 7 days

SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

# Default env file path (relative to this folder)
KEYS_ENV_DIR = Path(__file__).resolve()
DEFAULT_ENV_PATH = str((KEYS_ENV_DIR.parent.parent.parent.parent / "keys.env").resolve())
print(f"DEFAULT_ENV_PATH : 2 {DEFAULT_ENV_PATH}")


DEFAULT_IS_PARAGRAPH_ENABLE = False
DEFAULT_PARAGRAPH_END_STR = ""
DEFAULT_INCLUDE_MARKER = False
DEFAULT_MARKER_CONTAINS = False

# DEFAULT_RERANK_PROMPT_TEMPLATE = (
#     "You are a retrieval re-ranker.\n"
#     "Given a user question and a list of candidate contexts, select the most relevant items.\n"
#     "Rules:\n"
#     "- Choose exactly {choose_k} distinct indices.\n"
#     "- Prefer contexts that directly contain facts needed to answer.\n"
#     "- Avoid redundant/duplicate contexts.\n"
#     "- Output ONLY valid JSON, no extra text.\n\n"
#     "Return JSON format:\n"
#     "{{\n"
#     '  "selected_indices": [0, 2, 5],\n'
#     '  "reasons": ["short reason 1", "short reason 2", "short reason 3"]\n'
#     "}}\n\n"
#     "Question:\n{query}\n\n"
#     "Candidates:\n{candidates}\n"
# )

DEFAULT_RERANK_PROMPT_TEMPLATE = (
"""
You are a retrieval re-ranker.
Given a user question and a list of candidate contexts, select the most relevant items.
Rules:
- Choose exactly {choose_k} distinct indices.
- Prefer contexts that directly contain facts needed to answer.
- Avoid redundant/duplicate contexts.
- Output ONLY valid JSON, no extra text.

Return JSON format:
{{
  "selected_indices": [0, 2, 5],
  "reasons": ["short reason 1", "short reason 2", "short reason 3"]
}}

Question:
{query}

Candidates:
{candidates}


""".strip()
)

# DEFAULT_ANSWER_PROMPT_TEMPLATE = (
#     "You are an assistant that answers using BOTH the retrieved context and the recent conversation history.\n"
#     "IMPORTANT RULES:\n"
#     "- Prefer the Context for factual answers.\n"
#     "- Use History only to keep continuity (follow-ups, pronouns).\n"
#     "- If neither History nor Context contains the answer, reply exactly: "
#     '"\"I don\'t know based on the provided context.\"\n"\n'
#     "- Keep the answer clear and concise.\n\n"
#     "History (last turns):\n{history}\n\n"
#     "Context:\n{context}\n\n"
#     "Question: {query}\n\n"
#     "Answer:"
# )

DEFAULT_ANSWER_PROMPT_TEMPLATE = (
"""
You are an assistant that answers strictly from retrieved context.
IMPORTANT RULES:
- Use ONLY the information in the Context.
- If the Context does not contain the answer, reply exactly: "I don't know based on the provided context."
- Keep the answer clear and concise.

Context:
{context}

Question: {query}

Answer:
""".strip()
)

DEFAULT_ENABLE_AUTO_TRANSLATE = False
DEFAULT_TRANSLATE_PROMPT_TEMPLATE = (
         """
    You are a translation engine.

    Task:
    - Translate the user text into natural English.
    Rules:
    - Output ONLY the English translation.
    - No explanations, no quotes, no extra text.
    - Keep proper nouns, IDs, emails, URLs, and numbers unchanged.
    - If the text is already English, output it unchanged.

    User text:
    {text}
    """.strip()
)

DEFAULT_ENABLE_REWRITE = False

DEFAULT_REWRITE_PROMPT_TEMPLATE = (
         """
You are a query rewriting assistant for a retrieval-augmented generation (RAG) system.

Your job is to rewrite the user's current message into a single, clear, standalone search query
that can be used to retrieve documents from a vector database.

Rules:
- Use the conversation only to resolve references (e.g. "it", "that", "the second one").
- Do NOT introduce new topics.
- Do NOT answer the user.
- Do NOT include chatty or conversational text.
- Output ONLY the rewritten search query.
- If the user query is already clear and standalone, return it unchanged.

Recent conversation:
{history}

Current user question:
{query}

Rewrite this into one concise standalone retrieval query.
    """.strip()
)

SETTINGS_FILE_NAME = "rag_settings.json"


def default_settings() -> Dict[str, Any]:
    print(f"DEFAULT_ENV_PATH::- {DEFAULT_ENV_PATH}")
    print(f"DEFAULT_DOCS_DIR::- {DEFAULT_DOCS_DIR}")
    return {
        "qdrant_url": DEFAULT_QDRANT_URL,
        # "qdrant_api_key": DEFAULT_QDRANT_API_KEY,
        "collection_prefix": DEFAULT_COLLECTION_PREFIX,
        "topk_retrieve": DEFAULT_TOPK_RETRIEVE,
        "topk_use": DEFAULT_TOPK_USE,
        "enable_rerank": DEFAULT_ENABLE_RERANK,
        "text_group_lines": DEFAULT_TEXT_GROUP_LINES,
        "txt_chunk_chars": DEFAULT_TXT_CHUNK_CHARS,
        "txt_overlap": DEFAULT_TXT_OVERLAP,
        "batch_size": DEFAULT_BATCH_SIZE,
        "is_paragraph_enable": DEFAULT_IS_PARAGRAPH_ENABLE,
        "paragraph_end_str": DEFAULT_PARAGRAPH_END_STR,
        "include_marker": DEFAULT_INCLUDE_MARKER,
        "marker_contains": DEFAULT_MARKER_CONTAINS,
        "enable_structured_csv_lookup": ENABLE_STRUCTURED_CSV_LOOKUP,
        "enable_exact_filter_first": ENABLE_EXACT_FILTER_FIRST,
        "enable_qdrant_hybrid_search_csv": ENABLE_QDRANT_HYBRID_SEARCH_CSV,
        "docs_dir": DEFAULT_DOCS_DIR, #default_docs_dir(project_root),
        "rerank_prompt_template": DEFAULT_RERANK_PROMPT_TEMPLATE,
        "answer_prompt_template": DEFAULT_ANSWER_PROMPT_TEMPLATE,
        "translate_prompt_template": DEFAULT_TRANSLATE_PROMPT_TEMPLATE,
        "enable_auto_translate": DEFAULT_ENABLE_AUTO_TRANSLATE,
        "rewrite_prompt_template": DEFAULT_REWRITE_PROMPT_TEMPLATE,
        "enable_rewrite": DEFAULT_ENABLE_REWRITE,        
        "embedding_model": EMBEDDING_MODEL,
        "main_model": DEFAULT_MODEL,
        "translate_model": DEFAULT_MODEL,
        "rewrite_model": DEFAULT_MODEL,
        "main_provider": OLLAMA_PROVIDER,
        "embedding_provider": OLLAMA_PROVIDER,
        "translate_provider": OLLAMA_PROVIDER,
        "rewrite_provider": OLLAMA_PROVIDER,
        "env_path": DEFAULT_ENV_PATH,
        "redis_url": DEFAULT_REDIS_URL,
        "redis_store": DEFAULT_REDIS_STORE,
        "redis_prefix": DEFAULT_REDIS_PREFIX,        
        "app_id": DEFAULT_APP_ID,
        "session_id": DEFAULT_SESSION_ID,
        "user_id": DEFAULT_USER_ID,
        "history_turns": DEFAULT_HISTORY_TURNS,
        "history_rewrite_turns": DEFAULT_HISTORY_REWRITE_TURNS,
        "history_max_turns": DEFAULT_HISTORY_MAX_TURNS,
        "history_ttl_seconds": DEFAULT_HISTORY_TTL_SECONDS,       
        # Providers (separate main/embedding)
        # Optional: dotenv file path (relative to project root or absolute)
        # Optional: keys also may be passed here, but env vars are recommended.
        # "openai_api_key": "",
        # "gemini_api_key": "",
    }