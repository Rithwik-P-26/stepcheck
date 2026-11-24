"""Shared exception type. Every expected failure is a StepCheckError with a stable code.

Codes are part of the public contract (the frontend switches on them). Do not invent new codes
without telling the lead; use the closest existing one.
"""

from __future__ import annotations

from typing import Any

from stepcheck.schemas import AppError, ErrorCode


class StepCheckError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        recoverable: bool = True,
        user_action: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.recoverable = recoverable
        self.user_action = user_action
        self.details = details or {}

    def to_app_error(self) -> AppError:
        return AppError(
            code=self.code,
            message=self.message,
            recoverable=self.recoverable,
            user_action=self.user_action,
        )
