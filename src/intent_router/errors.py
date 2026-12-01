"""Typed exceptions for intent-router-py."""

from __future__ import annotations


class IntentRouterError(Exception):
    """Base exception raised by intent-router-py."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ConfigError(IntentRouterError):
    """Raised when configuration loading or validation fails."""

    def __init__(self, message: str, *, code: str = "CONFIG_INVALID") -> None:
        super().__init__(code, message, retryable=False)


class RouterNotReadyError(IntentRouterError):
    """Raised when routing is requested before the router has been warmed."""

    def __init__(
        self,
        message: str = "The intent router is not warmed. Call warm() first.",
        *,
        code: str = "ROUTER_UNAVAILABLE",
    ) -> None:
        super().__init__(code, message, retryable=True)


class EmbedderError(IntentRouterError):
    """Raised when an embedding provider fails or produces invalid vectors."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(code, message, retryable=retryable)


class ArtifactError(IntentRouterError):
    """Raised when a pinned model artifact is missing or fails checksum verification."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, retryable=False)


class StorageError(IntentRouterError):
    """Raised when SQLite storage operations or stored blobs are invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, retryable=False)
