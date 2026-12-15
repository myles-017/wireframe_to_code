"""Fixed WCAG AA Tailwind palette (Q#8, F-067). Pure data plus contrast verification helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

AA_NORMAL_TEXT = 4.5
AA_NON_TEXT = 3.0

# Tailwind v3 hex values for every colour used by the palette.
TAILWIND_HEX: dict[str, str] = {
    "white": "#ffffff",
    "slate-50": "#f8fafc",
    "slate-300": "#cbd5e1",
    "slate-500": "#64748b",
    "slate-700": "#334155",
    "slate-900": "#0f172a",
    "blue-700": "#1d4ed8",
    "blue-800": "#1e40af",
}


@dataclass(frozen=True)
class Surface:
    """A background surface and the foreground classes verified against it."""

    name: str
    bg: str
    fg: str
    muted: str
    link: str
    border: str | None = None


PAGE = Surface("page", "bg-white", "text-slate-900", "text-slate-700", "text-blue-700")
CARD = Surface("card", "bg-slate-50", "text-slate-900", "text-slate-700", "text-blue-700", "border-slate-300")
# Links on the dark surface use white (+ underline) since blue-700 fails there.
DARK = Surface("dark", "bg-slate-900", "text-white", "text-white", "text-white")
SURFACES: dict[str, Surface] = {s.name: s for s in (PAGE, CARD, DARK)}

LINK_EXTRA = ("underline",)
PRIMARY_BUTTON = ("bg-blue-700", "text-white", "hover:bg-blue-800")
INPUT = ("bg-white", "text-slate-900", "border-slate-500")


@dataclass(frozen=True)
class ContrastPair:
    fg: str  # Tailwind class, e.g. ``text-slate-900``
    bg: str  # Tailwind class, e.g. ``bg-white`` or ``hover:bg-blue-800``
    min_ratio: float = AA_NORMAL_TEXT

    @property
    def ratio(self) -> float:
        return contrast_ratio(class_hex(self.fg), class_hex(self.bg))


def _pairs() -> tuple[ContrastPair, ...]:
    out: list[ContrastPair] = []
    for s in SURFACES.values():
        for fg in dict.fromkeys((s.fg, s.muted, s.link)):
            out.append(ContrastPair(fg, s.bg))
    out.append(ContrastPair("text-white", "bg-blue-700"))
    out.append(ContrastPair("text-white", "hover:bg-blue-800"))
    out.append(ContrastPair("text-slate-900", "bg-white"))  # input text on input bg
    out.append(ContrastPair("border-slate-500", "bg-white", AA_NON_TEXT))  # input border (non-text)
    return tuple(out)


VERIFIED_PAIRS: tuple[ContrastPair, ...] = _pairs()

ALLOWED_COLOUR_CLASSES: frozenset[str] = frozenset(
    c
    for group in (
        *((s.bg, s.fg, s.muted, s.link, s.border) for s in SURFACES.values()),
        PRIMARY_BUTTON,
        INPUT,
    )
    for c in group
    if c
)

_PREFIX = r"(?:bg|text|border(?:-[xytblrse])?|ring(?:-offset)?|outline|fill|stroke|divide|accent|caret|decoration|placeholder|shadow|from|via|to)"
_NAMES = r"(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)"
_COLOUR_RE = re.compile(
    rf"^{_PREFIX}-(?:(?:white|black|transparent|current|inherit)|{_NAMES}-\d{{2,3}}|\[(?:#|rgb|hsl|oklch).*\])(?:/\d+)?$"
)


def is_colour_utility(cls: str) -> bool:
    """True when ``cls`` (variants allowed) is a Tailwind colour utility."""
    return bool(_COLOUR_RE.match(cls.rsplit(":", 1)[-1]))


def class_hex(cls: str) -> str:
    """Hex colour for a palette class (variant and utility prefix stripped)."""
    base = cls.rsplit(":", 1)[-1]
    token = re.sub(r"^(?:bg|text|border)-", "", base)
    return TAILWIND_HEX[token]


def _luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    chans = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255
        chans.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """WCAG 2.x contrast ratio between two hex colours."""
    a, b = _luminance(fg_hex), _luminance(bg_hex)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def verify_aa() -> list[tuple[ContrastPair, float]]:
    """Return the verified pairs whose computed ratio is below their threshold (empty when all pass)."""
    return [(p, p.ratio) for p in VERIFIED_PAIRS if p.ratio < p.min_ratio]
