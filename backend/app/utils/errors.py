"""Shared HTTP API exception type for consistent error responses."""

from __future__ import annotations

from collections.abc import Sequence


class ApiError(Exception):
    """Structured error mapped directly to ErrorResponse by FastAPI handlers."""

    def __init__(
        self,
        *,
        status_code: int,
        error: str,
        message: str,
        details: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error = error
        self.message = message
        self.details = list(details)
