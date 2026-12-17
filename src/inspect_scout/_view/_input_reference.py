"""Reference-mode scanner inputs for live result details."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, NamedTuple

from starlette.requests import Request

from .._scanspec import ScanTranscripts


InputReferenceReason = Literal[
    "not_resolved", "forbidden", "not_found", "too_large", "unavailable"
]
"""Why a reference row's input could not be shown."""


class InputReferenceUnavailable(Exception):
    """A reference row's input can't be resolved.

    `message` is shown to the viewer's user, so it must not name URIs,
    buckets or keys.
    """

    def __init__(self, reason: InputReferenceReason, message: str) -> None:
        super().__init__(message)
        self.reason: InputReferenceReason = reason
        self.message = message


class ResolvedInput(NamedTuple):
    """The two input columns as pre-serialized JSON, as stored in copy mode."""

    input: str
    input_data: str | None


InputReferenceResolver = Callable[
    [Request, Mapping[str, Any], ScanTranscripts | None], Awaitable[ResolvedInput]
]
"""Resolve the reference columns of a result row using the scan's transcript source.

The host must authorize the source before reading it. Raise
`InputReferenceUnavailable` for a user-visible refusal. Other exceptions
propagate to the server's error handling.
"""
