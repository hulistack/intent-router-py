"""Pinned embedding model artifacts and SHA-256 verification/provisioning."""

from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..errors import ArtifactError

EMBEDDING_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Pinned HuggingFace file specification with SHA-256 digest and size cap."""

    repo: str
    revision: str
    file: str
    local: str
    sha256: str
    max_bytes: int


MULTILINGUAL_E5_SMALL_ARTIFACTS: tuple[ModelArtifact, ...] = (
    ModelArtifact(
        repo="Xenova/multilingual-e5-small",
        revision=EMBEDDING_REVISION,
        file="config.json",
        local="multilingual-e5-small/config.json",
        sha256="cb99455288675345e1a4f411438d5d0adbba5fbd3a67ea4fb03c015433b996c1",
        max_bytes=64 * 1024 * 1024,
    ),
    ModelArtifact(
        repo="Xenova/multilingual-e5-small",
        revision=EMBEDDING_REVISION,
        file="tokenizer_config.json",
        local="multilingual-e5-small/tokenizer_config.json",
        sha256="a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
        max_bytes=64 * 1024 * 1024,
    ),
    ModelArtifact(
        repo="Xenova/multilingual-e5-small",
        revision=EMBEDDING_REVISION,
        file="tokenizer.json",
        local="multilingual-e5-small/tokenizer.json",
        sha256="0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        max_bytes=64 * 1024 * 1024,
    ),
    ModelArtifact(
        repo="Xenova/multilingual-e5-small",
        revision=EMBEDDING_REVISION,
        file="special_tokens_map.json",
        local="multilingual-e5-small/special_tokens_map.json",
        sha256="d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
        max_bytes=64 * 1024 * 1024,
    ),
    ModelArtifact(
        repo="Xenova/multilingual-e5-small",
        revision=EMBEDDING_REVISION,
        file="onnx/model_quantized.onnx",
        local="multilingual-e5-small/onnx/model_quantized.onnx",
        sha256="f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
        max_bytes=150_000_000,
    ),
)


def verify_artifact(path: str | Path, expected_sha256: str) -> None:
    """Verify that ``path`` exists and matches ``expected_sha256``."""
    target = Path(path)
    if not target.is_file():
        raise ArtifactError("ARTIFACT_MISSING", f"Model artifact not found: {target}")

    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)

    actual = digest.hexdigest()
    if actual != expected_sha256:
        raise ArtifactError(
            "ARTIFACT_CHECKSUM_MISMATCH",
            f"Model artifact checksum mismatch for {target}. Reprovision from the pinned revision.",
        )


def verify_models(
    directory: str | Path,
    artifacts: Sequence[ModelArtifact] = MULTILINGUAL_E5_SMALL_ARTIFACTS,
) -> None:
    """Verify every pinned model artifact inside ``directory``."""
    root = Path(directory)
    for artifact in artifacts:
        verify_artifact(root / artifact.local, artifact.sha256)


def provision_models(
    directory: str | Path,
    artifacts: Sequence[ModelArtifact] = MULTILINGUAL_E5_SMALL_ARTIFACTS,
    *,
    timeout: float = 600.0,
) -> list[Path]:
    """Download and SHA-256-verify pinned model artifacts into ``directory``."""
    root = Path(directory)
    verified_paths: list[Path] = []

    for artifact in artifacts:
        target = root / artifact.local
        if target.exists():
            verify_artifact(target, artifact.sha256)
            verified_paths.append(target)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target.with_name(f"{target.name}.download-{os.getpid()}-{uuid.uuid4().hex}")
        url = f"https://huggingface.co/{artifact.repo}/resolve/{artifact.revision}/{artifact.file}"

        try:
            from .. import __version__

            digest = hashlib.sha256()
            total_bytes = 0
            request = urllib.request.Request(
                url, headers={"User-Agent": f"intent-router-py/{__version__}"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise ArtifactError(
                        "ARTIFACT_DOWNLOAD_FAILED",
                        f"Model download failed for {artifact.local} with HTTP {status}.",
                    )
                with temp_path.open("wb") as out:
                    while chunk := response.read(65536):
                        total_bytes += len(chunk)
                        if total_bytes > artifact.max_bytes:
                            raise ArtifactError(
                                "ARTIFACT_SIZE_EXCEEDED",
                                f"Download for {artifact.local} exceeded size budget ({artifact.max_bytes} bytes).",
                            )
                        digest.update(chunk)
                        out.write(chunk)

            if digest.hexdigest() != artifact.sha256:
                raise ArtifactError(
                    "ARTIFACT_CHECKSUM_MISMATCH",
                    f"Downloaded checksum mismatch for {artifact.local}.",
                )

            os.replace(temp_path, target)
            verified_paths.append(target)
        except urllib.error.URLError as exc:
            raise ArtifactError(
                "ARTIFACT_DOWNLOAD_FAILED",
                f"Failed to download {artifact.local}: {exc}",
            ) from exc
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return verified_paths
