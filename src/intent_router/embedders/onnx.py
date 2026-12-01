"""Local CPU ONNX embedder for pinned Xenova/multilingual-e5-small."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..errors import EmbedderError
from ..vectors import unit_vector
from .artifacts import EMBEDDING_REVISION, verify_models


class OnnxE5Embedder:
    """Offline CPU ONNX embedder backed by ``onnxruntime`` and ``tokenizers``."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        verify_checksums: bool = True,
        max_tokens: int = 512,
        threads: int = 1,
        dimension: int = 384,
    ) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EmbedderError(
                "EMBEDDER_UNAVAILABLE",
                "OnnxE5Embedder requires optional dependencies. Install with: pip install 'intent-router-py[onnx]'",
            ) from exc

        self._np = np
        self._dimension = dimension
        self._max_tokens = max_tokens
        self._model_id = f"onnx:Xenova/multilingual-e5-small@{EMBEDDING_REVISION}"

        root = Path(model_dir).expanduser().resolve()
        if verify_checksums:
            verify_models(root)
            model_root = root / "multilingual-e5-small"
        else:
            candidate = root / "multilingual-e5-small"
            model_root = candidate if candidate.is_dir() else root

        tokenizer_path = model_root / "tokenizer.json"
        onnx_path = model_root / "onnx" / "model_quantized.onnx"
        if not tokenizer_path.is_file() or not onnx_path.is_file():
            raise EmbedderError(
                "EMBEDDER_UNAVAILABLE",
                f"Missing ONNX model files under {model_root}.",
            )

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.no_truncation()
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = threads
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        encodings = self._tokenizer.encode_batch(list(texts))
        max_len = max((len(enc.ids) for enc in encodings), default=0)
        if max_len > self._max_tokens:
            raise EmbedderError(
                "ROUTER_CONTEXT",
                f"Input length {max_len} exceeds the embedding tokenizer limit ({self._max_tokens}).",
            )

        np = self._np
        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)

        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run(None, feeds)
        last_hidden = outputs[0]
        if last_hidden.ndim != 3 or last_hidden.shape[0] != len(texts) or last_hidden.shape[2] != self._dimension:
            raise EmbedderError(
                "ROUTER_VECTOR",
                f"Unexpected ONNX output shape {getattr(last_hidden, 'shape', None)}.",
            )

        mask = attention_mask[..., np.newaxis].astype(np.float32)
        summed = (last_hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        return [list(unit_vector(row, self._dimension)) for row in pooled.tolist()]

    def close(self) -> None:
        self._session = None
