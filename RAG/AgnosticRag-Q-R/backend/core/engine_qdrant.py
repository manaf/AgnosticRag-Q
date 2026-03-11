from __future__ import annotations

from collections import OrderedDict
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, List, Tuple

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models as qmodels

from core.providers.base import EmbeddingProvider, ChatProvider
from default_config import ENABLE_EXACT_FILTER_FIRST, ENABLE_QDRANT_HYBRID_SEARCH_CSV, ENABLE_STRUCTURED_CSV_LOOKUP, ENABLE_MUVERA_FOR_MULTI_VECTOR_IMAGE, USE_MUVERA_FOR_MULTI_VECTOR_IMAGE


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    text: str
    source_file: str
    row_index: int
    fields: Dict[str, str]

@dataclass
class AnswerQueryParams:
    query: str
    collection_prefix: str
    answer_prompt_template: str
    enable_rewrite: bool
    top_k_retrieve: int
    top_k_use: int
    enable_rerank: bool
    history_block: str
    history_rewrite_block: str
    enable_exact_filter_first: bool     

@dataclass
class build_index_from_folder_Params:
    docs_dir: Path
    collection_prefix: str
    batch_size: int
    txt_chunk_chars: int
    txt_overlap: int
    group_lines: int
    is_paragraph_enable: bool=False
    paragraph_end_str: str=""
    include_marker: bool=False
    marker_contains: bool=False
    enable_structured_csv_lookup: bool=ENABLE_STRUCTURED_CSV_LOOKUP
    enable_qdrant_hybrid_search_csv: bool=ENABLE_QDRANT_HYBRID_SEARCH_CSV
    enable_muvera_for_multi_vector_image: bool=ENABLE_MUVERA_FOR_MULTI_VECTOR_IMAGE
    # use_muvera_for_multi_vector_image: bool=USE_MUVERA_FOR_MULTI_VECTOR_IMAGE

class RAGEngineQdrant:
    def __init__(
        self,
        qdrant_url: str,
        qdrant_api_key: str,
        collection_prefix: str,
        embedding_client: EmbeddingProvider,
        chat_client: ChatProvider,
        translate_chat_client: ChatProvider,
        rewrite_chat_client: ChatProvider,
        embedding_model_name: str,
        main_model_name: str,
        translate_model_name: str,
        rewrite_model_name: str,
        rerank_prompt_template: str,
        answer_prompt_template: str,
        translate_prompt_template: str,
        rewrite_prompt_template: str,
        enable_auto_translate: bool,
        enable_rewrite: bool,
        enable_qdrant_hybrid_search_csv: bool = ENABLE_QDRANT_HYBRID_SEARCH_CSV,
        enable_muvera_for_multi_vector_image: bool = ENABLE_MUVERA_FOR_MULTI_VECTOR_IMAGE,
        use_muvera_for_multi_vector_image: bool = USE_MUVERA_FOR_MULTI_VECTOR_IMAGE,
    ):
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key or None
        self.collection_prefix = collection_prefix

        self.client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)

        self.embedding_client = embedding_client
        self.chat_client = chat_client
        self.translate_chat_client = translate_chat_client
        self.rewrite_chat_client = rewrite_chat_client

        self.embedding_model_name = embedding_model_name
        self.main_model_name = main_model_name
        self.translate_model_name = translate_model_name
        self.rewrite_model_name = rewrite_model_name

        self.collection_name: Optional[str] = None
        self.vector_dim: Optional[int] = None

        self.rerank_prompt_template = rerank_prompt_template
        self.answer_prompt_template = answer_prompt_template
        self.translate_prompt_template = translate_prompt_template
        self.rewrite_prompt_template = rewrite_prompt_template
        self.enable_auto_translate = enable_auto_translate
        self.enable_rewrite = enable_rewrite
        self.needs_history = "{history}" in self.answer_prompt_template

        self.enable_qdrant_hybrid_search_csv = enable_qdrant_hybrid_search_csv
        self.enable_qdrant_hybrid_search_csv_Dense_only = False

        self.enable_muvera_for_multi_vector_image = enable_muvera_for_multi_vector_image
        self.use_muvera_for_multi_vector_image = use_muvera_for_multi_vector_image
        self.is_multivector_image_provider = bool(getattr(self.embedding_client, "is_multivector_image", False))

        self._muvera = None

        if self.enable_muvera_for_multi_vector_image:
            from fastembed.postprocess.muvera import Muvera

            self.vector_dim = self._detect_vector_dim()

            dim = int(self.vector_dim)

            self._muvera = Muvera(
                dim=dim,
                k_sim=6,
                dim_proj=16,
                r_reps=20,
                random_seed=42,
            )

    def _detect_vector_dim(self) -> int:
        # generate a small test embedding to detect dimension
        q_emb = self._embed("test")  # shape [T, dim]

        if hasattr(q_emb, "detach"):  # torch tensor
            q_emb = q_emb.detach().cpu().numpy()

        if q_emb.ndim != 2:
            raise RuntimeError(f"Expected 2D embedding, got {q_emb.shape}")

        return int(q_emb.shape[1])

    # Normalize string values for payload fields : for csv columns
    @staticmethod
    def _norm_value(v: str) -> str:
        # trim and collapse whitespace
        v = (v or "").strip()
        v = re.sub(r"\s+", " ", v)
        # normalize spaces around commas (important for diagnosis lists)
        v = re.sub(r"\s*,\s*", ", ", v)
        return v

    # Store each CSV column as a payload field for exact filtering.
    @staticmethod
    def _row_to_payload_fields(df: pd.DataFrame, row: pd.Series) -> Dict[str, str]:
        """
        Store each CSV column as a payload field for exact filtering.
        Normalize values so ' O24.415, Z3A.25' becomes 'O24.415, Z3A.25'.
        """
        fields: Dict[str, str] = {}
        for col in df.columns:
            val = row.get(col)
            if pd.notna(val):
                fields[str(col).strip()] = RAGEngineQdrant._norm_value(str(val))
        return fields

    def get_or_preview_collection_name(self) -> str:
        """
        Returns the collection name for the current embedding model.
        If collection_name not set yet, it probes embedding dim and builds the name.
        Does NOT create the collection in Qdrant.
        """
        if self.collection_name:
            return self.collection_name

        dim = self._embedding_dim() #int(self._embed("dimension probe").shape[0])
        return self.get_collection_name(dim)
    
    @staticmethod
    def _slug(s: str) -> str:
        return s.replace(":", "_").replace("/", "_").replace("\\", "_").replace(" ", "_")

    def _is_multivector_image_provider(self) -> bool:
        return bool(getattr(self.embedding_client, "is_multivector_image", False))

    def _embedding_dim(self) -> int:
        """
        Returns the base embedding dimension:
        - dense text embeddings: [dim]
        - ColQwen/ColPali: [tokens/patches, dim] -> return dim (axis=-1)
        """
        probe = self._embed("dimension probe")
        if self._is_multivector_image_provider():
            if probe.ndim != 2:
                raise RuntimeError(f"Expected 2D embedding for multi-vector provider, got shape={probe.shape}")
            return int(probe.shape[1])
        return int(probe.shape[0])
    
    def _embed(self, text: str) -> np.ndarray:
        return self.embedding_client.embed(text)
    
    def chat_stream(self, prompt: str):
        """
        Stream answer tokens from the configured chat provider.
        """
        return self.chat_client.stream_chat(prompt)

    def _chat(self, prompt: str) -> str:
        return self.chat_client.chat(prompt)

    def _chat_translate(self, prompt: str) -> str:
        return self.translate_chat_client.chat(prompt)

    def _chat_rewrite(self, prompt: str) -> str:
        return self.rewrite_chat_client.chat(prompt)

    def get_collection_name(self, dim: int) -> str:
        # Multi-vector image collections (ColQwen / ColPali) use a different schema.
        if self._is_multivector_image_provider():
            muvera = "muvera" if bool(self.enable_muvera_for_multi_vector_image) else "nomuvera"
            return f"{self.collection_prefix}__{self._slug(self.embedding_model_name)}__multivector_image__dim{dim}__{muvera}"

        mode = "hybrid" if self.enable_qdrant_hybrid_search_csv else "dense"
        return f"{self.collection_prefix}__{self._slug(self.embedding_model_name)}__dim{dim}__{mode}"
       
    def _collection_is_hybrid(self, collection: str) -> bool:
        try:
            info = self.client.get_collection(collection)
            print("params.vectors =", type(info.config.params.vectors), info.config.params.vectors)
            print("params.sparse_vectors =", type(info.config.params.sparse_vectors), info.config.params.sparse_vectors)            
            params = info.config.params

            # Helper: extract mapping of vector configs
            def as_map(x):
                if x is None:
                    return None
                if isinstance(x, Mapping):
                    return x
                if hasattr(x, "vectors") and isinstance(x.vectors, Mapping):
                    return x.vectors
                return None

            dense_map = as_map(getattr(params, "vectors", None))
            # In some versions, named dense vectors are stored in params.vectors.vectors
            if dense_map is None:
                dense_map = as_map(getattr(getattr(params, "vectors", None), "vectors", None))

            sparse_obj = getattr(params, "sparse_vectors", None)
            sparse_map = as_map(sparse_obj)
            if sparse_map is None and sparse_obj is not None:
                sparse_map = as_map(getattr(sparse_obj, "vectors", None))

            dense_ok = bool(dense_map and ("dense" in dense_map))
            bm25_ok = bool(sparse_map and ("bm25" in sparse_map))

            print(f"Hybrid check for collection '{collection}': dense_ok={dense_ok}, bm25_ok={bm25_ok}")
            return dense_ok and bm25_ok
        except Exception:
            return False        

    def _ensure_collection(self, dim: int, recreate_if_needed: bool = False) -> str:
        """Ensure collection exists with the right schema."""
        collection = self.get_collection_name(dim)

        # --- Multi-vector image schema (ColQwen / ColPali) ---
        if self._is_multivector_image_provider():
            # Lazy import: only needed when using Muvera
            muvera_enabled = bool(self.enable_muvera_for_multi_vector_image)

            # If the requested collection does not exist and we are NOT re-indexing,
            # fall back to the alternate muvera/nomuvera variant instead of creating
            # an empty collection. Both variants store the "original" vector, so
            # querying with muvera=False against a __muvera collection works fine.
            if not recreate_if_needed and not self.client.collection_exists(collection_name=collection):
                alt_suffix = "muvera" if not muvera_enabled else "nomuvera"
                alt_collection = (
                    f"{self.collection_prefix}__{self._slug(self.embedding_model_name)}"
                    f"__multivector_image__dim{dim}__{alt_suffix}"
                )
                if self.client.collection_exists(collection_name=alt_collection):
                    # Use the existing alternate collection.
                    # Force muvera=False so search methods always use using_vector="original",
                    # which is present in both __muvera and __nomuvera collections.
                    self.enable_muvera_for_multi_vector_image = False
                    self.collection_name = alt_collection
                    self.vector_dim = dim
                    return alt_collection

            # Create / recreate collection if needed

            if not self.client.collection_exists(collection_name=collection) or recreate_if_needed:
                # dist = qmodels.Distance.DOT if muvera_enabled else qmodels.Distance.COSINE
                vectors_config: Dict[str, qmodels.VectorParams] = {
                    "original": qmodels.VectorParams(
                        size=dim,
                        distance=qmodels.Distance.DOT,  # dot product works better for multi-vector (token/patch) matching than cosine
                        multivector_config=qmodels.MultiVectorConfig(
                            comparator=qmodels.MultiVectorComparator.MAX_SIM
                        ),
                    )
                }

                if muvera_enabled:
                    # from fastembed.postprocess.muvera import Muvera  # type: ignore

                    # Default parameters from your demo (FDE size = 2^k_sim * dim_proj * r_reps)
                    # muvera = Muvera(
                    #     dim=dim,
                    #     k_sim=6,
                    #     dim_proj=16,
                    #     r_reps=20,
                    #     random_seed=42,
                    # )
                    muvera_fde_size = (2 ** self._muvera.k_sim) * self._muvera.dim_proj * self._muvera.r_reps

                    vectors_config["muvera_fde"] = qmodels.VectorParams(
                        size=muvera_fde_size,
                        distance=qmodels.Distance.DOT,
                    )

                # Recreate if it exists and user asked us to
                if self.client.collection_exists(collection_name=collection):
                    if recreate_if_needed:
                        # self.client.recreate_collection(collection_name=collection, vectors_config=vectors_config)
                        self.client.delete_collection(collection_name=collection)
                        self.client.create_collection(collection_name=collection, vectors_config=vectors_config)
                else:
                    self.client.create_collection(collection_name=collection, vectors_config=vectors_config)

            self.collection_name = collection
            self.vector_dim = dim
            return collection

        """
        If hybrid=True:
          - dense named vector: 'dense'
          - sparse vector: 'bm25' (BM25)
        """
        # --- Text / dense / hybrid schema ---
        if self.client.collection_exists(collection_name=collection):
            if self.enable_qdrant_hybrid_search_csv and (not self._collection_is_hybrid(collection)):
                # Existing collection is not hybrid (or incompatible) -> recreate as hybrid.
                if recreate_if_needed:
                    self.client.delete_collection(collection_name=collection)
                    self.client.create_collection(
                    # self.client.recreate_collection(
                        collection_name=collection,
                        vectors_config={
                            "dense": qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE)
                        },
                        sparse_vectors_config={
                            "bm25": qmodels.SparseVectorParams(modifier=qmodels.Modifier.IDF)
                        },
                    )
                else:
                    # Don't recreate during search. Just raise so you notice mismatch.
                    raise RuntimeError(
                        f"Collection '{collection}' exists but is not hybrid-compatible (missing dense/bm25)."
                    )
        else:
            if self.enable_qdrant_hybrid_search_csv:
                self.client.create_collection(
                    collection_name=collection,
                    vectors_config={
                        "dense": qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE)
                    },
                    sparse_vectors_config={
                        "bm25": qmodels.SparseVectorParams(modifier=qmodels.Modifier.IDF)
                    },
                )
            else:
                self.client.create_collection(
                    collection_name=collection,
                    vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
                )

        self.collection_name = collection
        self.vector_dim = dim
        return collection
    

    @staticmethod
    def _stable_chunk_id(source_file: str, row_index: int, text: str) -> str:
        ns = uuid.UUID("12345678-1234-5678-1234-567812345678")
        key = f"{source_file}::{row_index}::{text}"
        return str(uuid.uuid5(ns, key))

    @staticmethod
    def _row_to_chunk_text(df: pd.DataFrame, row: pd.Series) -> str:
        pairs = []
        for col in df.columns:
            val = row.get(col)
            if pd.notna(val):
                pairs.append(f"{col}={val}")
        return " | ".join(pairs).strip()

    @staticmethod
    def split_text_to_chunks1(text: str, chunk_chars: int, overlap: int, group_lines: int) -> List[str]:
        text = (text or "").strip()
        if not text:
            return []
        if overlap >= chunk_chars:
            overlap = max(0, chunk_chars // 4)

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return []

        blocks: List[str] = []
        if group_lines <= 1:
            blocks = lines
        else:
            for i in range(0, len(lines), group_lines):
                blocks.append("\n".join(lines[i:i + group_lines]))

        chunks: List[str] = []

        def split_long(block: str):
            n = len(block)
            start = 0
            while start < n:
                end = min(n, start + chunk_chars)
                part = block[start:end].strip()
                if part:
                    chunks.append(part)
                if end >= n:
                    break
                start = max(0, end - overlap)

        for b in blocks:
            if len(b) <= chunk_chars:
                chunks.append(b)
            else:
                split_long(b)

        return chunks

    @staticmethod
    def split_text_to_chunks(
        text: str,
        chunk_chars: int = 900,
        overlap: int = 120,
        group_lines: int = 1,
        is_paragraph_enable: bool = False,
        paragraph_end_str: str = "",
        include_marker: bool = False,
        marker_contains: bool = False,
    ) -> list[str]:
        text = (text or "")
        if not text.strip():
            return []

        if chunk_chars <= 0:
            raise ValueError("chunk_chars must be > 0")
        if overlap < 0:
            raise ValueError("overlap must be >= 0")
        if overlap >= chunk_chars:
            overlap = max(0, chunk_chars // 4)

        chunks: list[str] = []

        def split_long_block(block: str):
            block = (block or "").strip()
            if not block:
                return
            n = len(block)
            start = 0
            while start < n:
                end = min(n, start + chunk_chars)
                part = block[start:end].strip()
                if part:
                    chunks.append(part)
                if end >= n:
                    break
                start = max(0, end - overlap)

        # ----------------------------
        # Paragraph mode
        # ----------------------------
        if is_paragraph_enable:
            lines_raw = text.splitlines()  # keep blanks
            blocks: list[str] = []
            buf: list[str] = []

            end_marker = (paragraph_end_str or "").strip()
            use_blank_line = (end_marker == "")

            def flush_buf():
                nonlocal buf
                block = "\n".join([ln.rstrip() for ln in buf]).strip()
                if block:
                    blocks.append(block)
                buf = []

            def is_end_marker_line(stripped_line: str) -> bool:
                if use_blank_line:
                    return False
                if not end_marker:
                    return False
                if marker_contains:
                    return end_marker in stripped_line
                return stripped_line == end_marker

            for ln in lines_raw:
                raw = ln.rstrip("\n")
                stripped = raw.strip()

                # blank line ends paragraph
                if use_blank_line and stripped == "":
                    flush_buf()
                    continue

                # marker ends paragraph (exact or contains)
                if is_end_marker_line(stripped):
                    if include_marker:
                        buf.append(raw)
                    flush_buf()
                    continue

                # normal line
                if stripped != "":
                    buf.append(raw)

            flush_buf()

            # Optional grouping inside paragraph mode
            if group_lines > 1:
                grouped_blocks: list[str] = []
                for b in blocks:
                    ls = [x for x in b.splitlines() if x.strip()]
                    for i in range(0, len(ls), group_lines):
                        grouped_blocks.append("\n".join(ls[i:i + group_lines]))
                blocks = grouped_blocks

            for b in blocks:
                if len(b) <= chunk_chars:
                    chunks.append(b)
                else:
                    split_long_block(b)

            return chunks

        # ----------------------------
        # Line-aware chunking (existing)
        # ----------------------------
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return []

        if group_lines <= 1:
            blocks = lines
        else:
            blocks = []
            for i in range(0, len(lines), group_lines):
                blocks.append("\n".join(lines[i:i + group_lines]))

        for b in blocks:
            if len(b) <= chunk_chars:
                chunks.append(b)
            else:
                split_long_block(b)

        return chunks
    
    def _index_images_from_folder(self, docs_dir: Path) -> int:
        """
        Index all images under docs_dir (recursive).
        Requires embedding_client to implement embed_image().
        """
        if not self._is_multivector_image_provider():
            raise RuntimeError("Image indexing requested but embedding provider is not a multi-vector image provider.")

        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
        image_paths = [p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        if not image_paths:
            return 0

        # Create image collection
        dim = int(self._embedding_dim())
        self._ensure_collection(dim, recreate_if_needed=True)

        # Muvera instance only if enabled (kept in-memory during indexing)
        # muvera = None
        muvera_enabled = bool(self.enable_muvera_for_multi_vector_image)
        # if muvera_enabled:
            # from fastembed.postprocess.muvera import Muvera  # type: ignore
            # muvera = Muvera(dim=dim, k_sim=6, dim_proj=16, r_reps=20, random_seed=42)

        total = 0
        for p in image_paths:
            print(f"Indexing image: {p}")
            emb = self.embedding_client.embed_image(str(p))
            # emb: [patches, dim]
            if emb.ndim != 2 or emb.shape[1] != dim:
                raise RuntimeError(f"Image embedding dim mismatch for '{p}': expected (*,{dim}), got {emb.shape}")

            vector_data: Dict[str, Any] = {"original": emb.tolist()}
            if muvera_enabled and self._muvera is not None:
                muvera_fde = self._muvera.process_document(emb)  # fixed dim
                vector_data["muvera_fde"] = muvera_fde.tolist()

            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"image:{p.as_posix()}"))
            payload = {
                "path": str(p.resolve()),
                "filename": p.name,
                "source_file": str(p.resolve()),  # full absolute path for reliable serving
                "row_index": 0,
                "embedding_model": self.embedding_model_name,
                "type": "image",
            }
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    qmodels.PointStruct(id=point_id, vector=vector_data, payload=payload)
                ],
            )
            total += 1
        return total

    def build_index_from_folder(
        self,
        params: build_index_from_folder_Params
    ) -> int:
        self.collection_prefix = params.collection_prefix
        self.enable_qdrant_hybrid_search_csv = params.enable_qdrant_hybrid_search_csv;
        params.docs_dir = Path(params.docs_dir)
        if not params.docs_dir.exists():
            raise FileNotFoundError(f"Docs folder not found: {params.docs_dir}")

        # If the folder contains images and the embedding provider is ColQwen/ColPali,
        # build a multi-vector image index instead of text chunks.
        if self._is_multivector_image_provider():
            exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
            has_images = any(p.is_file() and p.suffix.lower() in exts for p in params.docs_dir.rglob("*"))
            if has_images:
                # NOTE: image collections are schema-incompatible with dense/hybrid text collections.
                # If you need both, use separate collection_prefix values.
                return self._index_images_from_folder(params.docs_dir)

        records: List[ChunkRecord] = []

        for csv_path in sorted(params.docs_dir.glob("*.csv")):
            df = pd.read_csv(csv_path)
            for i, row in df.iterrows():
                text = self._row_to_chunk_text(df, row)
                if not text:
                    continue
                chunk_id = self._stable_chunk_id(csv_path.name, int(i), text)
                if params.enable_structured_csv_lookup  or self.enable_qdrant_hybrid_search_csv:
                    fields = self._row_to_payload_fields(df, row)
                else:
                    fields = {}
                # fields = self._row_to_payload_fields(df, row)
                records.append(ChunkRecord(chunk_id, text, csv_path.name, int(i), fields))

        for txt_path in sorted(params.docs_dir.glob("*.txt")):
            content = txt_path.read_text(encoding="utf-8", errors="ignore")
            chunks = self.split_text_to_chunks(content, params.txt_chunk_chars, params.txt_overlap, params.group_lines,
                                               params.is_paragraph_enable, params.paragraph_end_str,params.include_marker,params.marker_contains)
            for idx, ch in enumerate(chunks):
                if not ch:
                    continue
                chunk_id = self._stable_chunk_id(txt_path.name, int(idx), ch)
                records.append(ChunkRecord(chunk_id, ch, txt_path.name, int(idx), {}))

        if not records:
            return 0

        dim = self._embedding_dim() #int(self._embed("dimension probe").shape[0])

        self._ensure_collection(dim, recreate_if_needed=True)

        total = 0
        for start in range(0, len(records), params.batch_size):
            batch = records[start:start + params.batch_size]
            points: List[qmodels.PointStruct] = []
            for rec in batch:
                vec = self._embed(rec.text)
                if vec.shape[0] != dim:
                    raise RuntimeError(f"Embedding dim mismatch: expected {dim}, got {vec.shape[0]}")
                payload = {
                    "text": rec.text,
                    "source_file": rec.source_file,
                    "row_index": rec.row_index,
                    "embedding_model": self.embedding_model_name,
                }
                if params.enable_structured_csv_lookup or (self.enable_qdrant_hybrid_search_csv and rec.source_file.lower().endswith(".csv")):
                    payload.update(rec.fields)  # add ClaimType, Initial_PayerId, ...

                if self.enable_qdrant_hybrid_search_csv and rec.source_file.lower().endswith(".csv"):
                    # payload.update(rec.fields)  # add ClaimType, Initial_PayerId, ...
                    points.append(
                        qmodels.PointStruct(
                            id=rec.chunk_id,
                            vector={
                                "dense": vec.tolist(),
                                "bm25": qmodels.Document(text=rec.text, model="qdrant/bm25"),
                            },
                            payload=payload,
                        )
                    )
                elif self.enable_qdrant_hybrid_search_csv:
                    # For non-CSV (e.g. TXT), still store dense under the named vector to keep collection consistent.
                    points.append(qmodels.PointStruct(id=rec.chunk_id, vector={"dense": vec.tolist()}, payload=payload))
                else:
                    points.append(qmodels.PointStruct(id=rec.chunk_id, vector=vec.tolist(), payload=payload))
            self.client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)

        return total

    def _ensure_ready_for_query(self):
        if self.collection_name and self.vector_dim:
            return
        dim = self._embedding_dim() #int(self._embed("dimension probe").shape[0])

        self._ensure_collection(dim, recreate_if_needed=False)

    # For CSV 
    # Captures: Key = Value   (Value can include commas/spaces until | or newline)
    # PAIR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_ ]*)\s*=\s*([^|\n\r]+)")
    PAIR_RE = re.compile(
        r'(?i)([a-z][a-z0-9\s]*?)\s*[:=]\s*([^|\n\r,;]+?)(?=\s*[:=]|\s*$|\s*[|;,])',
        re.MULTILINE
    )

    # For CSV 
    @staticmethod
    def normalize_key(k: str) -> str:
        k = k.strip().lower()
        k = re.sub(r"[^a-z0-9]+", "", k)
        return k

    # For CSV 
    @staticmethod
    def dedupe_pairs_keep_last(pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Dedupe by normalized key, keep the LAST value.
        """
        temp = OrderedDict()
        for k, v in pairs:
            nk = RAGEngineQdrant.normalize_key(k)
            temp[nk] = (k, v)  # last wins
        return list(temp.values())
    
    # For CSV 
    @staticmethod
    def extract_kv_pairs(user_text: str) -> List[Tuple[str, str]]:
        pairs = []
        for m in RAGEngineQdrant.PAIR_RE.finditer(user_text):
            key = m.group(1).strip().replace(" ", "")
            val = m.group(2).strip()
            val = re.sub(r"\s+", " ", val).strip()
            pairs.append((key, val))
        return pairs
    
    # For CSV : get only key=value pairs from human query
    @staticmethod
    def canonical_kv_only(user_text: str) -> str:
        """
        Extract ONLY key=value pairs from a human query.
        Output format: Key=Value | Key=Value | ...
        """
        pairs = RAGEngineQdrant.extract_kv_pairs(user_text)
        if not pairs:
            return ""  # no key=value found
        pairs = RAGEngineQdrant.dedupe_pairs_keep_last(pairs)
        return " | ".join([f"{k}={v}" for k, v in pairs])
    
    # For CSV 
    @staticmethod
    def _parse_kv_query(query: str) -> Dict[str, str]:
        """
        Parse: "A=1 | B=2" => {"A":"1","B":"2"}
        Values are normalized to match indexing normalization.
        """
        out: Dict[str, str] = {}
        q = (query or "").strip()
        if not q or "=" not in q:
            return out

        parts = [p.strip() for p in q.split("|")]
        for p in parts:
            # if "=" not in p:
            #     continue
            if "=" in p:
                k, v = p.split("=", 1)
            elif ":" in p:
                k, v = p.split(":", 1)
            else:
                continue
            # k, v = p.split("=", 1)
            k = k.strip()
            v = RAGEngineQdrant._norm_value(v)  # normalize here too
            if k:
                out[k] = v
        return out

    def search_qdrant(self, query: str, top_k: int, enable_exact_filter_first: bool = ENABLE_EXACT_FILTER_FIRST, 
            #    enable_qdrant_hybrid_search_csv: bool = ENABLE_QDRANT_HYBRID_SEARCH_CSV
               ) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        self._ensure_ready_for_query()

        # Multi-vector image search (ColQwen / ColPali)
        if self._is_multivector_image_provider():
            muvera_enabled = bool(self.enable_muvera_for_multi_vector_image)
            use_muvera = bool(self.use_muvera_for_multi_vector_image)
            q_emb = self._embed(query)  # [T, dim]
            if q_emb.ndim != 2:
                raise RuntimeError(f"Expected 2D query embedding for multi-vector provider, got shape={q_emb.shape}")

            using_vector: Optional[str] = "original"
            query_payload: Any = q_emb.tolist()

            if muvera_enabled and use_muvera:
                # from fastembed.postprocess.muvera import Muvera  # type: ignore
                # muvera = Muvera(dim=int(self.vector_dim or q_emb.shape[1]), k_sim=6, dim_proj=16, r_reps=20, random_seed=42)
                query_payload = self._muvera.process_query(q_emb).tolist()
                using_vector = "muvera_fde"

            res = self.client.query_points(
                collection_name=self.collection_name,
                query=query_payload,
                using=using_vector,
                limit=int(top_k),
                with_payload=True,
                with_vectors=False,
            )
            hits = res.points or []
            out: List[Dict[str, Any]] = []
            for h in hits:
                payload = h.payload or {}
                out.append({
                    "score": float(h.score),
                    "text": str(payload.get("text", "")),
                    "source_file": str(payload.get("source_file", payload.get("filename", ""))),
                    "row_index": int(payload.get("row_index", -1)),
                })
            return out

        query_kv_only = query
     
        if enable_exact_filter_first:
            # 1) Exact filter search first (for structured key=value queries) : csv row to payload fields
            query_kv_only = self.canonical_kv_only(query)
            kv = self._parse_kv_query(query_kv_only)
            if kv:
                must_conditions = [
                    qmodels.FieldCondition(key=k, match=qmodels.MatchValue(value=v))
                    for k, v in kv.items()
                ]
                flt = qmodels.Filter(must=must_conditions)

                points, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=flt,
                    limit=int(top_k),
                    with_payload=True,
                    with_vectors=False,
                )

                if points:
                    out: List[Dict[str, Any]] = []
                    for p in points:
                        payload = p.payload or {}
                        out.append({
                            "score": 1.0,  # exact match
                            "text": str(payload.get("text", "")),
                            "source_file": str(payload.get("source_file", "")),
                            "row_index": int(payload.get("row_index", -1)),
                        })
                    return out

        # 2) Fallback to vector similarity / hybrid fusion
        if self.enable_qdrant_hybrid_search_csv:
            if not self._collection_is_hybrid(self.collection_name):
                        raise RuntimeError(
                            f"Hybrid search is enabled, but collection '{self.collection_name}' "
                            "does not have both 'dense' and 'bm25' vectors. "
                            "You probably need to rebuild the index after changing hybrid setting."
                        )  
                       
            # 1. First, do a quick Dense-only search
            pairs = RAGEngineQdrant.extract_kv_pairs(query_kv_only)
            
            hits = [] # Initialize hits to empty list in case dense-only search is skipped, so we can check confidence later.
            is_dense_only_search = False
            if not pairs:
                is_dense_only_search = True
            if pairs and len(pairs) <= 1:
                # If there are 1 or 2 key=value pairs, we can try dense-only search first, as it may be sufficient and faster than hybrid.
                is_dense_only_search = True

            if is_dense_only_search:
                # 1. First, do a quick Dense-only search
                qvec = self._embed(query_kv_only).tolist()
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=qvec,
                    limit=int(top_k),
                    using="dense", # meaning: only consider the dense vector for initial search, ignore BM25 sparse vector for speed, only semantic search. We will check confidence and do hybrid if needed.
                    with_payload=True,
                    with_vectors=False,
                )
                hits = res.points or []
                self.enable_qdrant_hybrid_search_csv_Dense_only = True           

            # 2. Check the "Confidence": if the top hit is weak, try Hybrid
            if not hits or hits[0].score < 0.7:  # Adjust this threshold based on your data
                bm25_text = self.canonical_kv_only(query_kv_only).strip() or query_kv_only
                dense_q = self._embed(bm25_text).tolist()

                res = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        qmodels.Prefetch(
                            query=qmodels.Document(text=bm25_text, model="qdrant/bm25"),
                            using="bm25",
                            limit=max(int(top_k) * 8, 40),
                        ),
                        qmodels.Prefetch(
                            query=dense_q,
                            using="dense",
                            limit=max(int(top_k) * 8, 40),
                        ),
                    ],
                    query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
                    limit=int(top_k),
                    with_payload=True,
                    with_vectors=False,
                )
                hits = res.points or [] 
                self.enable_qdrant_hybrid_search_csv_Dense_only = False
        else:        
            # 3) Fallback to vector similarity        
            qvec = self._embed(query_kv_only).tolist()
            res = self.client.query_points(
                collection_name=self.collection_name,
                query=qvec,
                limit=int(top_k),
                with_payload=True,
                with_vectors=False,
            )
            hits = res.points or []

        out: List[Dict[str, Any]] = []
        for h in hits:
            payload = h.payload or {}
            out.append({
                "score": float(h.score),
                "text": str(payload.get("text", "")),
                "source_file": str(payload.get("source_file", "")),
                "row_index": int(payload.get("row_index", -1)),
            })
        return out

    def search_by_image(
        self,
        image,  # str path or PIL.Image
        top_k: int,
        collection_prefix: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar images using an image as the query embedding."""
        if not self._is_multivector_image_provider():
            raise RuntimeError(
                "search_by_image requires colpali or colqwen embedding provider."
            )
        if collection_prefix:
            self.collection_prefix = collection_prefix
        self._ensure_ready_for_query()

        q_emb = self.embedding_client.embed_image(image)  # [P, dim]
        if q_emb.ndim != 2:
            raise RuntimeError(
                f"Expected 2D image embedding, got shape={q_emb.shape}"
            )

        muvera_enabled = bool(self.enable_muvera_for_multi_vector_image)
        using_vector: Optional[str] = "original"
        query_payload: Any = q_emb.tolist()

        if muvera_enabled:
            from fastembed.postprocess.muvera import Muvera  # type: ignore
            muvera = Muvera(
                dim=int(self.vector_dim or q_emb.shape[1]),
                k_sim=6, dim_proj=16, r_reps=20, random_seed=42,
            )
            query_payload = muvera.process_query(q_emb).tolist()
            using_vector = "muvera_fde"

        res = self.client.query_points(
            collection_name=self.collection_name,
            query=query_payload,
            using=using_vector,
            limit=int(top_k),
            with_payload=True,
            with_vectors=False,
        )
        hits = res.points or []
        out: List[Dict[str, Any]] = []
        for h in hits:
            payload = h.payload or {}
            out.append({
                "score": float(h.score),
                "text": str(payload.get("text", "")),
                "source_file": str(payload.get("source_file", payload.get("filename", ""))),
                "row_index": int(payload.get("row_index", -1)),
            })
        return out

    @staticmethod
    def _extract_json_object(text: str) -> Optional[dict]:
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def rerank_with_llm(self, query: str, hits: List[Dict[str, Any]], choose_k: int) -> List[int]:
        if not hits:
            return []
        choose_k = max(1, min(int(choose_k), len(hits)))

        candidates_lines = [
            f"{idx}: (score={h['score']:.4f}, file={h['source_file']}, row={h['row_index']}) {h['text']}"
            for idx, h in enumerate(hits)
        ]
        candidates = "\n".join(candidates_lines)

        rerank_prompt = self.rerank_prompt_template.format(
            choose_k=choose_k,
            query=query,
            candidates=candidates,
        )

        try:
            out = self._chat(rerank_prompt)
            obj = self._extract_json_object(out)
            if not obj:
                raise ValueError("No JSON object found in rerank output.")
            indices = obj.get("selected_indices", [])
            clean: List[int] = []
            if isinstance(indices, list):
                for x in indices:
                    if isinstance(x, int) and 0 <= x < len(hits) and x not in clean:
                        clean.append(x)
            # fill
            for i in range(len(hits)):
                if len(clean) >= choose_k:
                    break
                if i not in clean:
                    clean.append(i)
            return clean[:choose_k]
        except Exception:
            return list(range(choose_k))

    @staticmethod
    def build_context(hits: List[Dict[str, Any]], indices: List[int]) -> str:
        blocks = []
        for rank, i in enumerate(indices, start=1):
            h = hits[i]
            blocks.append(
                f"[#{rank} | score={h['score']:.4f} | file={h['source_file']} | row={h['row_index']}]\n{h['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def clean_translation(s: str) -> str:
        """Remove wrapping quotes / code fences / leading labels."""
        if not s:
            return ""
        s = s.strip()

        # remove code fences
        s = re.sub(r"^```(?:text|json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)

        # remove common prefixes
        for prefix in ("Translation:", "English:", "Output:", "Answer:"):
            if s.lower().startswith(prefix.lower()):
                s = s[len(prefix):].strip()

        # strip surrounding quotes
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()

        return s.strip()

    @staticmethod
    def looks_english(text: str) -> bool:
        """
        Heuristic: if most letters are basic Latin, assume English.
        (Good enough to avoid translating already-English queries.)
        """
        if not text:
            return True
        letters = [ch for ch in text if ch.isalpha()]
        if not letters:
            return True
        latin = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
        return (latin / max(1, len(letters))) > 0.8

    def translate_to_english(
        self,
        text: str,
    ) -> str:
        """
        Translate any language -> English using an LLM.
        - provider: "ollama" | "openai" | "gemini"
        - model: the LLM model name for that provider
        - openai_client: OpenAI client instance (if provider="openai")
        - gemini_client: Gemini client instance (if provider="gemini")
        """
        text = (text or "").strip()
        if not text:
            return ""

                   
        try:
            prompt = self.translate_prompt_template.format(text=text)

            out = self._chat_translate(prompt)

            out = self.clean_translation(out)

            # last fallback if model returns empty
            return out or text

        except Exception:
            # if translation fails, do not break retrieval; return original
            return text        


    def rewrite_query_for_retrieval(self, query: str, *, history_block: str = "") -> str:
        """Rewrite the user's query into a standalone retrieval query (used for embedding/Qdrant).

        The rewrite step should NOT answer the question; it should only rephrase it so retrieval works better.
        """
        q = (query or "").strip()
        if not q:
            return ""

        if not self.enable_rewrite or not history_block:
            return q

        try:
            prompt = (self.rewrite_prompt_template or "").format(
                query=q,
                history=history_block or "",
            )
            out = (self._chat_rewrite(prompt) or "").strip()
            # Fallback: if model returns empty, do not break retrieval
            return out or q
        except Exception:
            return q


    def answer_query(
        self,
        params: AnswerQueryParams
    ) -> Dict[str, Any]:
        # If collection_prefix changed, invalidate the cached collection name so it gets recomputed
        if self.collection_prefix != params.collection_prefix:
            self.collection_name = None
            self.vector_dim = None
        self.collection_prefix = params.collection_prefix
        self.answer_prompt_template = params.answer_prompt_template
        self.needs_history = "{history}" in self.answer_prompt_template
        self.enable_rewrite = params.enable_rewrite
        # Prepares prompt/context/hits before streaming starts
        params.query = (params.query or "").strip()
        if not params.query:
            return {
                "answer": "", 
                "query": "",
                "rewrite_query": "",
                "prompt": "",
                "context": "",
                "hits": [],
                "selected": [],
                "collection": self.collection_name,
                "no_hits": True,
            }

        original_query = params.query
        if self.enable_auto_translate:
            params.query = self.translate_to_english(params.query)

        # Optional rewrite step (used ONLY for retrieval)
        rewrite_query = params.query
        if self.enable_rewrite:
            # Use a possibly shorter history window for rewrite, while keeping full history for answer.
            rewrite_query = self.rewrite_query_for_retrieval(
                params.query,
                history_block=(params.history_rewrite_block or params.history_block),
            )

        print("******************")
        print(f"original_query: {original_query}")
        print(f"translate_query: {params.query}") # translate
        print(f"rewrite_query: {rewrite_query}") # rewrite
        print("******************")
        hits = self.search_qdrant(
            rewrite_query,
            top_k=int(params.top_k_retrieve),
            enable_exact_filter_first=params.enable_exact_filter_first,
        )

        if not hits:
            return {
                "answer": "No retrieved data. Build the index first.",
                "query": params.query,
                "rewrite_query": rewrite_query,
                "prompt": "",
                "context": "",
                "hits": [],
                "selected": [],
                "collection": self.collection_name,
                "no_hits": True,
                "enable_qdrant_hybrid_search_csv_Dense_only": getattr(self, "enable_qdrant_hybrid_search_csv_Dense_only", None),
            }

        if params.enable_rerank:
            selected = self.rerank_with_llm(params.query, hits, choose_k=int(params.top_k_use))
        else:
            selected = list(range(min(int(params.top_k_use), len(hits))))

        context = self.build_context(hits, selected)

        prompt = self.answer_prompt_template.format(
            context=context,
            query=params.query,
            history=params.history_block or "",
            original_query= original_query # for set the answer as the Language of original_query : if enable_auto_translate
        )

        import time
        start = time.time()
        answer_text = self._chat(prompt)
        latency = time.time() - start

        return {
            "answer": answer_text,
            "query": params.query,
            "rewrite_query": rewrite_query,
            "prompt": prompt,
            "context": context,
            "hits": hits,
            "selected": selected,
            "latency": latency,
            "collection": self.collection_name,
            "no_hits": False,
            "enable_qdrant_hybrid_search_csv_Dense_only": getattr(self, "enable_qdrant_hybrid_search_csv_Dense_only", None),
        }
