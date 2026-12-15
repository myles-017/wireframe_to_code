"""Tolerant JSON recovery parser: fence stripping and brace balancing (F-022)."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from wireframe_to_code.grounding.schema import DraftGroundingOutput

_FENCE_BLOCK_RE = re.compile(
    r"```(?:json|JSON)?\s*\n(.*?)```",
    flags=re.DOTALL,
)
_OPEN_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?", flags=re.DOTALL)


class GroundingParseError(ValueError):
    """Base error raised when raw Vision-LLM output cannot be parsed into DraftGroundingOutput."""

    def __init__(
        self,
        message: str,
        *,
        raw_text: str,
        reason: str,
        call_result: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.reason = reason
        self.call_result = call_result


class JSONRecoveryError(GroundingParseError):
    """Raised when fence stripping and brace balancing cannot recover valid JSON."""


def _strip_fences(text: str) -> str:
    """Extract content from markdown code fences, including unclosed opening fences."""
    stripped = text.strip()
    match = _FENCE_BLOCK_RE.search(stripped)
    if match:
        return match.group(1).strip()
    if "```" in stripped:
        open_match = _OPEN_FENCE_RE.search(stripped)
        if open_match:
            remainder = stripped[open_match.end() :]
            remainder = remainder.replace("```", "")
            return remainder.strip()
    return stripped


def _extract_json_span(text: str) -> str:
    """Slice from the first '{' or '[' to the matching closing delimiter if balanced."""
    start = -1
    for idx, ch in enumerate(text):
        if ch in "{[":
            start = idx
            break
    if start == -1:
        return ""

    in_string = False
    escape = False
    stack: list[str] = []
    closing_for = {"{": "}", "[": "]"}

    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(closing_for[ch])
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                if not stack:
                    return text[start : idx + 1]
            elif not stack:
                return text[start:idx]

    # Truncated: return everything from the opening delimiter to EOF for balancing.
    return text[start:]


def _remove_trailing_commas(text: str) -> str:
    """Remove trailing commas before '}' or ']' outside string literals."""
    out: list[str] = []
    in_string = False
    escape = False
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _balance_brackets(text: str) -> str:
    """Close any unclosed string literal and open '{'/'[' brackets in LIFO order."""
    in_string = False
    escape = False
    stack: list[str] = []
    closing_for = {"{": "}", "[": "]"}
    out: list[str] = []

    for ch in text:
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
        elif ch in "{[":
            stack.append(closing_for[ch])
            out.append(ch)
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                out.append(ch)
            # Ignore unmatched stray closing delimiters.
        else:
            out.append(ch)

    result = "".join(out)
    if in_string:
        if escape:
            result = result[:-1]
        result += '"'

    result = result.rstrip()
    # Trim a dangling comma or colon left by truncation before closing containers.
    while result and result[-1] in ",:":
        if result[-1] == ":":
            result += " null"
            break
        result = result[:-1].rstrip()

    result = _remove_trailing_commas(result)
    if stack:
        result += "".join(reversed(stack))
    return result


def _trim_incomplete_tail(text: str) -> list[str]:
    """Generate progressively trimmed candidates for mid-token truncated JSON."""
    candidates: list[str] = []
    # Try cutting back to the last complete object/value boundary (',' or '}')
    for sep in ("}", "]"):
        pos = text.rfind(sep)
        while pos > 0:
            candidate = _balance_brackets(text[: pos + 1])
            if candidate not in candidates:
                candidates.append(candidate)
            pos = text.rfind(sep, 0, pos)
            if len(candidates) >= 8:
                break
    return candidates


def recover_json(raw_text: str) -> Any:
    """Recover a JSON object or array from noisy, fenced, or truncated model output (F-022)."""
    if not raw_text or not raw_text.strip():
        raise JSONRecoveryError(
            "Model returned empty output; cannot recover JSON.",
            raw_text=raw_text,
            reason="empty_output",
        )

    # Fast path: already valid JSON.
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    unfenced = _strip_fences(raw_text)
    span = _extract_json_span(unfenced)
    if not span:
        raise JSONRecoveryError(
            "No JSON object or array delimiter found in model output.",
            raw_text=raw_text,
            reason="no_json_found",
        )

    candidates = [
        span,
        _remove_trailing_commas(span),
        _balance_brackets(span),
    ]
    candidates.extend(_trim_incomplete_tail(span))

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError as exc:
            last_error = exc

    raise JSONRecoveryError(
        f"Failed to recover valid JSON from model output: {last_error}",
        raw_text=raw_text,
        reason="unrecoverable_json",
    )


def parse_draft_elements(raw_text: str) -> DraftGroundingOutput:
    """Recover JSON from raw_text and validate it into DraftGroundingOutput (F-022, F-023)."""
    recovered = recover_json(raw_text)
    if isinstance(recovered, list):
        payload: dict[str, Any] = {"elements": recovered}
    elif isinstance(recovered, dict):
        payload = recovered
    else:
        raise GroundingParseError(
            f"Expected JSON object or list, got {type(recovered).__name__}.",
            raw_text=raw_text,
            reason="invalid_root_type",
        )

    try:
        return DraftGroundingOutput.model_validate(payload)
    except ValidationError as exc:
        raise GroundingParseError(
            f"Recovered JSON failed DraftGroundingOutput validation: {exc}",
            raw_text=raw_text,
            reason="schema_validation_failed",
        ) from exc
