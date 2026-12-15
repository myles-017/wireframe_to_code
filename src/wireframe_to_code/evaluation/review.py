"""Interactive visual-fidelity review CLI appending answers and 1-5 ratings to review_log.md (F-132)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from wireframe_to_code.evaluation.dataset import REPO_ROOT

DEFAULT_REVIEW_LOG_PATH = REPO_ROOT / "src" / "reviews" / "review_log.md"
_REVIEW_HEADER = (
    "# Visual Review Log\n\n"
    "Human checkpoint decisions recorded per `ROADMAP.md` Section 5.\n\n"
    "| Date | Phase | Sketch / Fixture ID | Prompt / Question | User Answer & Notes |\n"
    "|---|---|---|---|---|\n"
)


class ReviewEntry(BaseModel):
    """Single logged human visual-review decision and optional 1-5 fidelity rating (F-132)."""

    date: str = Field(default_factory=lambda: date.today().isoformat())
    phase: str = "P12"
    sketch_id: str
    question: str
    answer: str
    rating: int | None = Field(default=None, ge=1, le=5)


def _escape_md_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def append_review_entries(log_path: Path, entries: Sequence[ReviewEntry]) -> None:
    """Append review rows cleanly to ``src/reviews/review_log.md``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists() or not log_path.read_text(encoding="utf-8").strip():
        log_path.write_text(_REVIEW_HEADER, encoding="utf-8")

    existing = log_path.read_text(encoding="utf-8")
    prefix = "" if existing.endswith("\n") else "\n"
    lines: list[str] = []
    for entry in entries:
        ans = entry.answer
        if entry.rating is not None:
            ans = f"[Rating: {entry.rating}/5] {ans}" if ans else f"[Rating: {entry.rating}/5]"
        row = (
            f"| {_escape_md_cell(entry.date)} | {_escape_md_cell(entry.phase)} "
            f"| {_escape_md_cell(entry.sketch_id)} | {_escape_md_cell(entry.question)} "
            f"| {_escape_md_cell(ans)} |"
        )
        lines.append(row)

    log_path.write_text(existing + prefix + "\n".join(lines) + "\n", encoding="utf-8")


def aggregate_ratings(entries: Sequence[ReviewEntry]) -> dict[str, Any]:
    """Aggregate 1-5 human visual-fidelity ratings with single-rater limitation noted (F-132)."""
    ratings = [e.rating for e in entries if e.rating is not None]
    if not ratings:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "histogram": {str(k): 0 for k in range(1, 6)},
            "limitation": "Single rater (author); stated as an evaluation limitation per F-132.",
        }

    arr = np.asarray(ratings, dtype=np.float64)
    std_val = float(np.std(arr, ddof=1)) if len(ratings) > 1 else 0.0
    return {
        "count": len(ratings),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(std_val, 4),
        "min": int(min(ratings)),
        "max": int(max(ratings)),
        "histogram": {str(k): ratings.count(k) for k in range(1, 6)},
        "limitation": "Single rater (author); stated as an evaluation limitation per F-132.",
    }


def run_interactive_review(
    items: Sequence[dict[str, Any]],
    *,
    phase: str = "P12",
    log_path: Path = DEFAULT_REVIEW_LOG_PATH,
    collect_rating: bool = True,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Print artifact paths, prompt the human reviewer, record answers and ratings (F-132)."""
    entries: list[ReviewEntry] = []
    for item in items:
        sid = str(item["sketch_id"])
        paths = [str(p) for p in item.get("paths", [])]
        question = str(item.get("question", "Confirm visual fidelity and list any issues:"))

        print_fn(f"\n=== [{phase}] {sid} ===")
        for p in paths:
            print_fn(f"  artifact: {p}")

        answer = input_fn(f"{question} ").strip()
        rating: int | None = None
        if collect_rating:
            while True:
                raw_rating = input_fn(f"Visual-fidelity rating for {sid} (1-5): ").strip()
                if raw_rating.isdigit() and 1 <= int(raw_rating) <= 5:
                    rating = int(raw_rating)
                    break
                print_fn("Please enter an integer between 1 and 5.")

        entries.append(
            ReviewEntry(
                phase=phase,
                sketch_id=sid,
                question=question,
                answer=answer,
                rating=rating,
            )
        )

    append_review_entries(log_path, entries)
    summary = aggregate_ratings(entries)
    return {
        "phase": phase,
        "log_path": str(log_path),
        "entries": [e.model_dump(mode="json") for e in entries],
        "rating_summary": summary,
    }


def _items_from_batch_dir(batch_dir: Path, variant: str = "proposed") -> list[dict[str, Any]]:
    variant_dir = batch_dir / variant
    if not variant_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for sketch_dir in sorted(p for p in variant_dir.iterdir() if p.is_dir()):
        rep_dir = sketch_dir / "rep_1"
        if not rep_dir.is_dir():
            continue
        candidate_paths = [
            p
            for p in (
                rep_dir / "sketch.jpg",
                rep_dir / "preprocessed.jpg",
                rep_dir / "ir_overlay.png",
                rep_dir / "desktop.png",
                rep_dir / "mobile.png",
            )
            if p.is_file()
        ]
        items.append(
            {
                "sketch_id": sketch_dir.name,
                "paths": candidate_paths,
                "question": "Does the rendered layout faithfully represent the hand-drawn sketch? (yes/notes)",
            }
        )
    return items


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive visual review & 1-5 fidelity rating logger (F-132)."
    )
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("--phase", default="P12")
    parser.add_argument("--variant", default="proposed")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_REVIEW_LOG_PATH)
    parser.add_argument("--no-rating", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    items = _items_from_batch_dir(args.batch_dir, variant=args.variant)
    if not items:
        print(f"No reviewable artifacts found under {args.batch_dir / args.variant}", file=sys.stderr)
        return 1

    result = run_interactive_review(
        items,
        phase=args.phase,
        log_path=args.log_path,
        collect_rating=not args.no_rating,
    )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Review logged -> {result['log_path']} | summary={result['rating_summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
