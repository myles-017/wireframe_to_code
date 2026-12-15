"""GT IR validation and visual overlay CLI for P12 Checkpoint 1 (F-121)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from wireframe_to_code.evaluation.dataset import (
    DEFAULT_DATA_DIR,
    DEFAULT_GT_OVERLAY_DIR,
    validate_and_render_gt_overlays,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate ground-truth IR annotations and render visual overlays (F-121)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GT_OVERLAY_DIR)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--sketches", nargs="*", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = validate_and_render_gt_overlays(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        split=args.split,
        requested_ids=args.sketches,
    )
    print(f"GT validation: {summary['valid_count']}/{summary['total']} valid")
    print(f"Report: {summary['report_md']}")
    for item in summary["sketches"]:
        tag = "PASS" if item["valid"] else f"FAIL ({item['violation_count']} violations)"
        print(f"  {item['sketch_id']} [{item['split']}] {tag} -> {item['overlay_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
