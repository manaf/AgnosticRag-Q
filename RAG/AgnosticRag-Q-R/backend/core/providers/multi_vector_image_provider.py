from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

from .base import EmbeddingProvider

# Optional heavy deps (torch, PIL, colpali_engine) are imported lazily
# so the rest of the app can still start even if these providers aren't used.


def _select_device_and_dtype():
    import torch

    if torch.cuda.is_available():
        device = "cuda"
        major, _ = torch.cuda.get_device_capability()
        # Ampere+ supports bf16 well
        if major >= 8:
            dtype = torch.bfloat16
            attn_impl = "flash_attention_2"
        else:
            dtype = torch.float16
            attn_impl = "eager"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
        attn_impl = "eager"
    else:
        device = "cpu"
        dtype = torch.float32
        attn_impl = "eager"
    return device, dtype, attn_impl


@dataclass
class MultiVectorImageConfig:
    model_name: str = "vidore/colqwen2-v1.0"
    # Resize to a stable size (optional)
    image_resize: Tuple[int, int] = (512, 512)


class MultiVectorImageEmbedding(EmbeddingProvider):
    """
    Multi-vector image embedding provider for Qdrant (Late Interaction / MaxSim).

    - embed(text) -> np.ndarray shape [T, 128]
    - embed_image(path|PIL.Image) -> np.ndarray shape [P, 128]
    """

    provider_name: str = "colqwen"
    is_multivector_image: bool = True
    vector_dim: int = 128  # token / patch vector dim

    def __init__(self, model: str | None = None):
        self.cfg = MultiVectorImageConfig(model_name=(model or MultiVectorImageConfig.model_name))
        self._initialized = False
        self._device = "cpu"
        self._query_cache = {}  # simple in-memory cache for processor outputs to speed up repeated queries (e.g. during development/debugging)

    # --- public API expected by the engine ---
    def embed(self, text: str) -> np.ndarray:
        self._lazy_init()
        return self._embed_query(text)

    def embed_image(self, image: Union[str, "Image.Image"]) -> np.ndarray:  # type: ignore[name-defined]
        self._lazy_init()
        return self._embed_image(image)

    # --- internals ---
    from typing import Tuple, Type

    def _select_col_model_and_processor(self, model_name: str) -> Tuple[type, type]:
        """
        Returns (ModelClass, ProcessorClass) based on model_name.
        """
        mn = (model_name or "").strip().lower()

        # ColQwen 2.5
        if "colqwen2.5" in mn or "colqwen2_5" in mn:
            from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
            self.provider_name = "colqwen"
            return ColQwen2_5, ColQwen2_5_Processor

        # ColQwen 2
        if "colqwen2" in mn:
            from colpali_engine.models import ColQwen2, ColQwen2Processor
            self.provider_name = "colqwen"
            return ColQwen2, ColQwen2Processor

        # ColPali
        if "colpali" in mn:
            from colpali_engine.models import ColPali, ColPaliProcessor
            self.provider_name = "colpali"
            return ColPali, ColPaliProcessor

        raise ValueError(f"Unsupported Col* model name: {model_name}")

    def _lazy_init(self):
        if self._initialized:
            return

        import torch
        import os
        try:
            torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        
        # from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
        # from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
        # from colpali_engine.models import ColQwen2, ColQwen2Processor

        # Choose proper model + processor based on model name
        ColModel, ColProcessor = self._select_col_model_and_processor(self.cfg.model_name)

        device, dtype, attn_impl = _select_device_and_dtype()
        self._device = device

        print(f"Loading device: {device}, dtype: {dtype}, attn_impl: {attn_impl}")

        # Download model to local cache with resume support so interrupted
        # downloads can continue rather than restarting from scratch.
        from huggingface_hub import snapshot_download
        print(f"Ensuring model {self.cfg.model_name!r} is fully downloaded (resume-safe)…")
        local_model_path = snapshot_download(
            repo_id=self.cfg.model_name,
            resume_download=True,
        )
        print(f"Model files ready at: {local_model_path}")

        self._processor = ColProcessor.from_pretrained(local_model_path, use_fast=True)

        print(f"Processor loaded. Loading model {self.cfg.model_name}...")

        self._model = ColModel.from_pretrained(
            local_model_path,
            torch_dtype=dtype,
            device_map=device,
            attn_implementation=attn_impl,
        ).eval()

        print(f"Model loaded on {device}.")

        self._torch = torch
        self._initialized = True

    def _normalize(self, x):
        # x: torch.Tensor [..., 128]
        return x / (x.norm(dim=-1, keepdim=True) + 1e-12)

    # def _embed_query(self, text: str) -> np.ndarray:
    #     with self._torch.no_grad():
    #         print(f"Embedding query: {text}")
    #         batch = self._processor.process_queries([text]).to(self._device)
    #         emb = self._model(**batch)[0]  # [T, 128]
    #         emb = self._normalize(emb)
    #         print(f"Query embedding shape: {emb.shape}")
    #     return emb.detach().cpu().numpy().astype(np.float32)

    # def _embed_query(self, text: str) -> np.ndarray:
    #     self._lazy_init()  # make sure model/processor are loaded

    #     # Optional: strip to avoid weird tokenization from accidental whitespace
    #     text = (text or "").strip()

    #     # Use inference_mode for best performance
    #     with self._torch.inference_mode():
    #         # if getattr(self, "debug", False):
    #         print(f"Embedding query: {text!r}")

    #         batch = self._processor.process_queries([text]).to(self._device)

    #         # ColQwen returns a tuple/list; first item is embeddings [T, 128]
    #         emb = self._model(**batch)[0]  # torch.Tensor [T, 128]
    #         emb = self._normalize(emb)

    #         # if getattr(self, "debug", False):
    #         print(f"Query embedding shape: {tuple(emb.shape)}")

    #     # Convert to numpy float32 on CPU (works for both CPU/GPU)
    #     # Note: no need for detach() under inference_mode
    #     emb_np = emb.to("cpu", non_blocking=True).contiguous().numpy().astype(np.float32, copy=False)
    #     print(f"Query embedding numpy shape: {emb_np.shape}, dtype: {emb_np.dtype}")
    #     return emb_np

    def _embed_query(self, text: str) -> np.ndarray:
        self._lazy_init()  # make sure model/processor are loaded

        # Optional: strip to avoid weird tokenization from accidental whitespace
        text = (text or "").strip()

        # Use inference_mode for best performance on both CPU and GPU
        with self._torch.inference_mode():
            print(f"Embedding query: {text!r}")
            # ---- processor cache ----
            batch = self._query_cache.get(text)

            if batch is None:
                batch = self._processor.process_queries([text])

                if self._device != "cpu":
                    batch = batch.to(self._device)

                self._query_cache[text] = batch

            # ---- forward pass ----
            emb = self._model(**batch)[0]
            emb = self._normalize(emb)
            print(f"Query embedding shape: {tuple(emb.shape)}")
        # Convert to numpy float32 on CPU (works for both CPU/GPU)
        # Note: no need for detach() under inference_mode
        return (
            emb.to("cpu")
            .contiguous()
            .numpy()
            .astype(np.float32, copy=False)
        )

    # def _embed_image(self, image: Union[str, "Image.Image"]) -> np.ndarray:  # type: ignore[name-defined]
    #     from PIL import Image

    #     if isinstance(image, str):
    #         img = Image.open(image).convert("RGB")
    #         close_after = True
    #     else:
    #         img = image.convert("RGB")
    #         close_after = False

    #     try:
    #         if self.cfg.image_resize:
    #             img = img.resize(self.cfg.image_resize, Image.Resampling.LANCZOS)

    #         with self._torch.no_grad():
    #             batch = self._processor.process_images([img]).to(self._device)
    #             emb = self._model(**batch)[0]  # [P, 128]
    #             emb = self._normalize(emb)
    #         return emb.detach().cpu().numpy().astype(np.float32)
    #     finally:
    #         if close_after:
    #             try:
    #                 img.close()
    #             except Exception:
    #                 pass


    # def _embed_image(self, image: Union[str, "Image.Image"]) -> np.ndarray:  # type: ignore[name-defined]
    #     self._lazy_init()

    #     from PIL import Image, ImageOps

    #     def _prepare_img(img: "Image.Image") -> "Image.Image":
    #         # Fix orientation from EXIF (common for phone photos)
    #         img = ImageOps.exif_transpose(img)
    #         img = img.convert("RGB")

    #         # Optional resize
    #         if self.cfg.image_resize:
    #             img = img.resize(self.cfg.image_resize, Image.Resampling.LANCZOS)
    #         return img

    #     # Load/prepare
    #     if isinstance(image, str):
    #         # Use context manager to ensure file handle closes (important on Windows)
    #         with Image.open(image) as im:
    #             img = _prepare_img(im)

    #             with self._torch.inference_mode():
    #                 batch = self._processor.process_images([img]).to(self._device)
    #                 emb = self._model(**batch)[0]  # [P, 128]
    #                 emb = self._normalize(emb)

    #         # Convert torch -> numpy float32 on CPU
    #         return (
    #             emb.to("cpu", non_blocking=True)
    #             .contiguous()
    #             .numpy()
    #             .astype(np.float32, copy=False)
    #         )

    #     else:
    #         img = _prepare_img(image)

    #         with self._torch.inference_mode():
    #             batch = self._processor.process_images([img]).to(self._device)
    #             emb = self._model(**batch)[0]  # [P, 128]
    #             emb = self._normalize(emb)

    #         return (
    #             emb.to("cpu", non_blocking=True)
    #             .contiguous()
    #             .numpy()
    #             .astype(np.float32, copy=False)
    #         )

    def _embed_image(self, image: Union[str, "Image.Image"]) -> np.ndarray:  # type: ignore[name-defined]
        self._lazy_init()

        from PIL import Image, ImageOps

        def _prepare_img(img: "Image.Image") -> "Image.Image":
            # Fix orientation from EXIF (important for phone photos)
            img = ImageOps.exif_transpose(img)

            # Convert to RGB only if needed (saves a little time)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Optional resize (only if configured)
            if self.cfg.image_resize:
                img = img.resize(self.cfg.image_resize, Image.Resampling.LANCZOS)

            return img

        def _embed_prepared(img: "Image.Image") -> np.ndarray:
            # Inference mode is faster than no_grad()
            with self._torch.inference_mode():
                batch = self._processor.process_images([img])

                # Avoid .to("cpu") overhead (it copies even on cpu)
                if self._device != "cpu":
                    batch = batch.to(self._device)

                emb = self._model(**batch)[0]  # [P, 128]
                emb = self._normalize(emb)

            # Convert torch -> numpy float32 (CPU/GPU safe)
            return (
                emb.to("cpu", non_blocking=True)
                .contiguous()
                .numpy()
                .astype(np.float32, copy=False)
            )

        # Load and process
        if isinstance(image, str):
            # Context manager closes file handle safely on Windows
            with Image.open(image) as im:
                img = _prepare_img(im)
                return _embed_prepared(img)

        # Already a PIL image
        img = _prepare_img(image)
        return _embed_prepared(img)        