from __future__ import annotations

import math

import pytest

from intent_router.errors import EmbedderError, StorageError
from intent_router.vectors import cosine_similarity, pack_vector, unit_vector, unpack_vector


def test_unit_vector_normalizes_and_checks_dimension() -> None:
    vec = unit_vector([3.0, 4.0], dimension=2)
    assert math.isclose(vec[0], 0.6, rel_tol=1e-9)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-9)
    assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-9)


@pytest.mark.parametrize(
    "bad_vector",
    [
        [],
        [0.0, 0.0],
        [math.nan, 1.0],
        [math.inf, 0.0],
        [-math.inf, 1.0],
    ],
)
def test_unit_vector_rejects_invalid_values(bad_vector: list[float]) -> None:
    with pytest.raises(EmbedderError) as exc_info:
        unit_vector(bad_vector)
    assert exc_info.value.code == "ROUTER_VECTOR"


def test_unit_vector_rejects_dimension_mismatch() -> None:
    with pytest.raises(EmbedderError) as exc_info:
        unit_vector([1.0, 0.0], dimension=3)
    assert exc_info.value.code == "ROUTER_VECTOR"


def test_cosine_similarity_and_mismatch() -> None:
    a = unit_vector([1.0, 1.0])
    b = unit_vector([1.0, 0.0])
    assert math.isclose(cosine_similarity(a, a), 1.0, rel_tol=1e-9)
    assert math.isclose(cosine_similarity(a, b), math.sqrt(0.5), rel_tol=1e-9)

    with pytest.raises(EmbedderError):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])
    with pytest.raises(EmbedderError):
        cosine_similarity([], [])


def test_pack_and_unpack_float32_blob() -> None:
    vec = unit_vector([0.25, -0.5, 0.75, 1.0])
    blob = pack_vector(vec)
    assert len(blob) == 16
    restored = unpack_vector(blob)
    assert len(restored) == 4
    for original, unpacked in zip(vec, restored, strict=True):
        assert math.isclose(original, unpacked, abs_tol=1e-6)


@pytest.mark.parametrize("bad_blob", [b"", b"\x00\x01\x02"])
def test_unpack_vector_rejects_corrupt_blob(bad_blob: bytes) -> None:
    with pytest.raises(StorageError) as exc_info:
        unpack_vector(bad_blob)
    assert exc_info.value.code == "STORAGE_CORRUPT_VECTOR"
