"""Canonical Tailwind class ordering (F-074): variants after base, then by utility group, then alphabetical."""

from __future__ import annotations

import re
from collections.abc import Iterable

_VARIANT_ORDER = ("md", "hover")

# Utility groups in output order: display → flex/grid → spacing → sizing → alignment → colour.
_GROUPS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"^(?:contents|flex|grid|block|hidden)$",
        r"^flex-(?:col|row|wrap)",
        r"^(?:items|justify)-",
        r"^grid-cols-",
        r"^gap-",
        r"^(?:p|px|py|pt|pb|pl|pr)-",
        r"^(?:min-h|min-w|max-w|max-h|h|w)-",
        r"^flex-1$",
        r"^aspect-",
        r"^self-",
        r"^underline$",
        r"^border$|^border-\d",
        r"^bg-",
        r"^text-",
        r"^border-",
    )
)


def _variant_rank(variants: list[str]) -> tuple[int, ...]:
    return tuple(_VARIANT_ORDER.index(v) + 1 if v in _VARIANT_ORDER else len(_VARIANT_ORDER) + 1 for v in variants)


def class_key(cls: str) -> tuple[tuple[int, ...], int, str]:
    *variants, base = cls.split(":")
    rank = next((i for i, g in enumerate(_GROUPS) if g.match(base)), len(_GROUPS))
    return (_variant_rank(variants), rank, cls)


def sort_classes(classes: Iterable[str]) -> list[str]:
    """Deduplicate and sort Tailwind classes into the canonical order."""
    return sorted(set(classes), key=class_key)
