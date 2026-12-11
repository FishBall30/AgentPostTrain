"""Structured, public domain errors for the deterministic shop simulator."""
from __future__ import annotations

from typing import Any


class ToolError(Exception):
    """Expected input, business-rule or simulated transport failure."""

    def __init__(
        self, code: str, message: str, *, retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details or {}

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message,
                "retryable": self.retryable, "details": self.details}
