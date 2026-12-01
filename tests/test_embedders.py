from __future__ import annotations

import builtins
import hashlib
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

from intent_router.config import EmbedderConfig
from intent_router.embedders import (
    MULTILINGUAL_E5_SMALL_ARTIFACTS,
    CallableEmbedder,
    OllamaEmbedder,
    OnnxE5Embedder,
    OpenAICompatibleEmbedder,
    create_embedder,
    verify_artifact,
    verify_models,
)
from intent_router.errors import ArtifactError, ConfigError, EmbedderError


def test_callable_embedder() -> None:
    emb = CallableEmbedder(lambda texts: [[3.0, 4.0] for _ in texts], model_id="demo", dimension=2)
    vecs = emb.embed(["a", "b"])
    assert len(vecs) == 2
    assert pytest.approx(vecs[0], abs=1e-6) == [0.6, 0.8]
    assert emb.embed([]) == []


def test_openai_compatible_embedder_with_mock_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        captured_auth.append(request.headers.get("authorization", ""))
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "text-embedding-3-small"
        # Return out-of-order index to verify sorting
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 2.0]},
                    {"index": 0, "embedding": [3.0, 4.0]},
                ]
            },
        )

    monkeypatch.setenv("TEST_OPENAI_KEY", "secret-token")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    emb = OpenAICompatibleEmbedder(
        model="text-embedding-3-small",
        base_url="https://api.example.com/v1",
        api_key_env="TEST_OPENAI_KEY",
        dimension=2,
        client=client,
    )
    vecs = emb.embed(["first", "second"])
    assert captured_auth == ["Bearer secret-token"]
    assert pytest.approx(vecs[0], abs=1e-6) == [0.6, 0.8]
    assert pytest.approx(vecs[1], abs=1e-6) == [0.0, 1.0]


def test_ollama_embedder_with_mock_transport_and_error() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    emb = OllamaEmbedder(model="nomic-embed-text", base_url="http://localhost:11434", client=client)
    assert emb.embed(["hello"]) == [[1.0, 0.0]]

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    bad_client = httpx.Client(transport=httpx.MockTransport(err_handler))
    bad_emb = OllamaEmbedder(model="nomic-embed-text", client=bad_client)
    with pytest.raises(EmbedderError) as exc_info:
        bad_emb.embed(["hello"])
    assert exc_info.value.code == "EMBEDDER_HTTP_ERROR"
    assert exc_info.value.retryable is True


def test_artifact_verification_pass_missing_and_mismatch(tmp_path: Path) -> None:
    sample = tmp_path / "config.json"
    content = b'{"test": true}'
    sample.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()

    verify_artifact(sample, expected)

    with pytest.raises(ArtifactError) as mismatch:
        verify_artifact(sample, "0" * 64)
    assert mismatch.value.code == "ARTIFACT_CHECKSUM_MISMATCH"

    with pytest.raises(ArtifactError) as missing:
        verify_artifact(tmp_path / "does_not_exist.json", expected)
    assert missing.value.code == "ARTIFACT_MISSING"

    # verify_models checks all 5 pinned files
    with pytest.raises(ArtifactError) as missing_models:
        verify_models(tmp_path, MULTILINGUAL_E5_SMALL_ARTIFACTS)
    assert missing_models.value.code == "ARTIFACT_MISSING"


def test_create_embedder_validation() -> None:
    assert create_embedder(EmbedderConfig(provider="none")) is None
    assert create_embedder(EmbedderConfig(provider="custom")) is None

    with pytest.raises(ConfigError):
        create_embedder(EmbedderConfig(provider="onnx"))
    with pytest.raises(ConfigError):
        create_embedder(EmbedderConfig(provider="openai"))
    with pytest.raises(ConfigError):
        create_embedder(EmbedderConfig(provider="ollama"))


def test_onnx_embedder_missing_deps_and_mocked_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Missing optional dependency raises clean EmbedderError
    real_import = builtins.__import__

    def fail_onnx(name: str, *args, **kwargs):
        if name in {"onnxruntime", "tokenizers", "numpy"}:
            raise ImportError(f"No module named {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_onnx)
    with pytest.raises(EmbedderError) as missing_exc:
        OnnxE5Embedder(tmp_path, verify_checksums=False)
    assert missing_exc.value.code == "EMBEDDER_UNAVAILABLE"

    # 2. Mocked numpy, tokenizers, and onnxruntime verify pooling & context limit
    monkeypatch.setattr(builtins, "__import__", real_import)

    class _FakeArray:
        def __init__(self, data) -> None:
            self._data = data
            self.ndim = 2 if isinstance(data[0], list) and not isinstance(data[0][0], list) else 3
            if self.ndim == 2:
                self.shape = (len(data), len(data[0]))
            else:
                self.shape = (len(data), len(data[0]), len(data[0][0]))

        def astype(self, _dtype):
            return self

        def __getitem__(self, item):
            # Support [..., np.newaxis]
            if isinstance(item, tuple) and len(item) == 2 and item[0] is Ellipsis:
                return _FakeArray([[[float(v)] for v in row] for row in self._data])
            return self._data[item]

        def __mul__(self, other):
            out = []
            for r_idx, row in enumerate(self._data):
                out_row = []
                for t_idx, tok in enumerate(row):
                    m = other._data[r_idx][t_idx][0]
                    out_row.append([val * m for val in tok])
                out.append(out_row)
            return _FakeArray(out)

        def sum(self, axis: int):
            assert axis == 1
            out = []
            for row in self._data:
                dim = len(row[0])
                sums = [sum(tok[d] for tok in row) for d in range(dim)]
                out.append(sums)
            return _FakeArray(out)

        def __truediv__(self, other):
            out = []
            for r_idx, row in enumerate(self._data):
                denom = other._data[r_idx][0]
                out.append([v / denom for v in row])
            return _FakeArray(out)

        def tolist(self):
            return self._data

    fake_np = types.ModuleType("numpy")
    fake_np.int64 = int
    fake_np.float32 = float
    fake_np.newaxis = None
    fake_np.asarray = lambda data, dtype=None: _FakeArray(data)
    fake_np.zeros_like = lambda arr, dtype=None: _FakeArray([[0 for _ in row] for row in arr._data])
    fake_np.clip = lambda arr, a_min=None, a_max=None: _FakeArray(
        [[max(a_min, val) for val in row] for row in arr._data]
    )

    class _FakeEncoding:
        def __init__(self, ids, attention_mask) -> None:
            self.ids = ids
            self.attention_mask = attention_mask

    class _FakeTokenizer:
        @classmethod
        def from_file(cls, _path: str):
            return cls()

        def no_truncation(self) -> None:
            return None

        def enable_padding(self, **_kwargs) -> None:
            return None

        def encode_batch(self, texts: list[str]):
            return [
                _FakeEncoding([1, 2, 3], [1, 1, 0]) if "long" not in t else _FakeEncoding(list(range(600)), [1] * 600)
                for t in texts
            ]

    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = _FakeTokenizer

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def get_inputs(self):
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(self, _outputs, feeds):
            batch = len(feeds["input_ids"]._data)
            # 3 tokens x 4 dims; third token is padded (mask=0)
            hidden = [[[3.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [99.0, 99.0, 99.0, 99.0]] for _ in range(batch)]
            return [_FakeArray(hidden)]

    class _FakeSessionOptions:
        pass

    class _FakeExecMode:
        ORT_SEQUENTIAL = 0

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.ExecutionMode = _FakeExecMode
    fake_ort.InferenceSession = _FakeSession

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_root = tmp_path / "multilingual-e5-small"
    (model_root / "onnx").mkdir(parents=True)
    (model_root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_root / "onnx" / "model_quantized.onnx").write_bytes(b"fake")

    emb = OnnxE5Embedder(tmp_path, verify_checksums=False, dimension=4, max_tokens=512)
    vecs = emb.embed(["hello"])
    assert len(vecs) == 1
    for actual, expected in zip(vecs[0], [0.6, 0.8, 0.0, 0.0], strict=True):
        assert abs(actual - expected) < 1e-6

    with pytest.raises(EmbedderError) as ctx_exc:
        emb.embed(["too long input"])
    assert ctx_exc.value.code == "ROUTER_CONTEXT"
