"""Pure-Python vector normalization, similarity, and binary float32 packing."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

from .errors import EmbedderError, StorageError


def unit_vector(vector: Sequence[float], dimension: int | None = None) -> tuple[float, ...]:
    """Validate and L2-normalize a vector into a float tuple."""
    if not vector:
        raise EmbedderError("ROUTER_VECTOR", "The embedding vector must not be empty.")
    if dimension is not None and len(vector) != dimension:
        raise EmbedderError(
            "ROUTER_VECTOR",
            f"Expected embedding dimension {dimension}, got {len(vector)}.",
        )
    floats: list[float] = []
    for value in vector:
        fval = float(value)
        if not math.isfinite(fval):
            raise EmbedderError("ROUTER_VECTOR", "The embedding vector contains non-finite values.")
        floats.append(fval)

    norm_sq = math.fsum(v * v for v in floats)
    norm = math.sqrt(norm_sq)
    if not math.isfinite(norm) or norm <= 0.0:
        raise EmbedderError("ROUTER_VECTOR", "The embedding vector has zero or invalid length.")
    return tuple(v / norm for v in floats)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product / cosine similarity for two equal-length unit vectors."""
    if len(a) != len(b):
        raise EmbedderError(
            "ROUTER_VECTOR",
            f"Cannot compute cosine similarity for mismatched dimensions ({len(a)} vs {len(b)}).",
        )
    if not a:
        raise EmbedderError("ROUTER_VECTOR", "Cannot compute cosine similarity for empty vectors.")
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def pack_vector(vector: Sequence[float]) -> bytes:
    """Pack a sequence of floats into a compact little-endian float32 BLOB."""
    if not vector:
        raise EmbedderError("ROUTER_VECTOR", "Cannot pack an empty vector.")
    return struct.pack(f"<{len(vector)}f", *(float(v) for v in vector))


def unpack_vector(blob: bytes) -> tuple[float, ...]:
    """Unpack a little-endian float32 BLOB into a tuple of floats."""
    if not blob or len(blob) % 4 != 0:
        raise StorageError(
            "STORAGE_CORRUPT_VECTOR",
            f"Stored embedding BLOB has invalid byte length ({len(blob)}).",
        )
    count = len(blob) // 4
    return struct.unpack(f"<{count}f", blob)
