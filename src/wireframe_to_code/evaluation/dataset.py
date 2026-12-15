"""Read-only dataset loader, dev/test split guard, privacy guard, and GT IR adapter (F-120–F-122, Q#17)."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig, IRValidationConfig
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.validate import ErrorReport, validate_ir

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_GT_OVERLAY_DIR = REPO_ROOT / "src" / "reviews" / "p12_gt_overlays"

# Q#17: Free OpenRouter endpoints known to log requests must not receive sensitive sketches by default.
BLOCKED_PRIVACY_MODELS: frozenset[str] = frozenset({"nvidia/nemotron-3.5-super-vl:free"})


class SplitViolationError(ValueError):
    """Raised when a calibration or dev-tuning workflow attempts to access the held-out test split (F-122)."""


class PrivacyPolicyError(ValueError):
    """Raised when an evaluation run attempts to route sketches through a logging endpoint (Q#17)."""


class SketchRecord(BaseModel):
    """Metadata and read-only file paths for a single dataset sketch (F-120)."""

    sketch_id: str
    image_path: Path
    annotation_path: Path
    page_type: str
    difficulty: str
    capture: str
    pen: str
    split: Literal["dev", "test"]
    n_elements: int = Field(ge=0)


def load_split(split_path: Path) -> dict[str, list[str]]:
    """Load and validate ``data/split.json`` ensuring dev and test splits are disjoint."""
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    dev_ids = [str(s) for s in raw.get("dev", [])]
    test_ids = [str(s) for s in raw.get("test", [])]
    overlap = set(dev_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"Split file {split_path} has overlapping dev/test IDs: {sorted(overlap)}")
    if not dev_ids or not test_ids:
        raise ValueError(f"Split file {split_path} must define non-empty 'dev' and 'test' lists.")
    return {"dev": dev_ids, "test": test_ids}


def load_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    split: Literal["dev", "test", "all"] = "dev",
    allow_test: bool = False,
    requested_ids: Sequence[str] | None = None,
) -> list[SketchRecord]:
    """Load dataset records from ``data/metadata.csv`` and ``data/split.json`` (read-only).

    Calibration and prompt-tuning scripts must call this with ``allow_test=False`` (default),
    causing any request for ``split != 'dev'`` or any test-split ID to raise ``SplitViolationError``.
    """
    split_path = data_dir / "split.json"
    split_map = load_split(split_path)
    dev_set = set(split_map["dev"])
    test_set = set(split_map["test"])

    if not allow_test:
        if split != "dev":
            raise SplitViolationError(
                f"Refused to load split='{split}' while allow_test=False (F-122 dev-only guard)."
            )
        if requested_ids:
            leaked = [sid for sid in requested_ids if sid in test_set]
            if leaked:
                raise SplitViolationError(
                    f"Refused to read held-out test-split sketch(es) {leaked} from {split_path} (F-122)."
                )

    metadata_path = data_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")

    records_by_id: dict[str, SketchRecord] = {}
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sid = str(row["sketch"]).strip()
            row_split = str(row["split"]).strip()
            if row_split not in {"dev", "test"}:
                raise ValueError(f"Invalid split '{row_split}' for sketch '{sid}' in {metadata_path}.")
            if row_split == "dev" and sid not in dev_set:
                raise ValueError(f"Sketch '{sid}' marked 'dev' in metadata.csv is absent from split.json.")
            if row_split == "test" and sid not in test_set:
                raise ValueError(f"Sketch '{sid}' marked 'test' in metadata.csv is absent from split.json.")

            image_path = data_dir / "sketches" / str(row["file"]).strip()
            annotation_path = data_dir / "annotations" / f"{sid}.json"
            if not image_path.is_file():
                raise FileNotFoundError(f"Sketch image not found: {image_path}")
            if not annotation_path.is_file():
                raise FileNotFoundError(f"Annotation JSON not found: {annotation_path}")

            records_by_id[sid] = SketchRecord(
                sketch_id=sid,
                image_path=image_path,
                annotation_path=annotation_path,
                page_type=str(row["page_type"]).strip(),
                difficulty=str(row["difficulty"]).strip(),
                capture=str(row["capture"]).strip(),
                pen=str(row["pen"]).strip(),
                split="dev" if row_split == "dev" else "test",
                n_elements=int(row["n_elements"]),
            )

    if requested_ids is not None:
        ordered_ids = list(requested_ids)
    elif split == "dev":
        ordered_ids = list(split_map["dev"])
    elif split == "test":
        ordered_ids = list(split_map["test"])
    else:
        ordered_ids = [*split_map["dev"], *split_map["test"]]

    out: list[SketchRecord] = []
    for sid in ordered_ids:
        if sid not in records_by_id:
            raise ValueError(f"Sketch '{sid}' not found in {metadata_path}.")
        rec = records_by_id[sid]
        if split != "all" and rec.split != split:
            if not allow_test and rec.split == "test":
                raise SplitViolationError(
                    f"Refused to read held-out test-split sketch '{sid}' (F-122)."
                )
            raise ValueError(f"Sketch '{sid}' belongs to split '{rec.split}', expected '{split}'.")
        out.append(rec)

    return out


def adapt_gt_annotation(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a ``data/annotations/*.json`` draft into our ``IR`` schema dict (read-only)."""
    if "aspect_ratio" in raw:
        aspect_ratio = float(raw["aspect_ratio"])
    else:
        img_size = raw.get("image_size")
        if isinstance(img_size, Sequence) and len(img_size) == 2 and float(img_size[1]) > 0:
            aspect_ratio = float(img_size[0]) / float(img_size[1])
        else:
            aspect_ratio = 1.0

    adapted_elements: list[dict[str, Any]] = []
    for raw_el in raw.get("elements") or []:
        if not isinstance(raw_el, Mapping):
            continue
        parent_val = raw_el.get("parent_id", raw_el.get("parent"))
        label_val = raw_el.get("label", raw_el.get("text"))
        el_dict: dict[str, Any] = {
            "id": str(raw_el["id"]),
            "type": str(raw_el["type"]),
            "bbox": raw_el["bbox"],
            "parent_id": str(parent_val) if parent_val is not None else None,
            "label": str(label_val) if label_val is not None else None,
            "functional_tag": raw_el.get("functional_tag"),
            "uncertain": bool(raw_el.get("uncertain", False)),
            "ocr_confidence": raw_el.get("ocr_confidence"),
        }
        adapted_elements.append(el_dict)

    return {
        "aspect_ratio": aspect_ratio,
        "elements": adapted_elements,
    }


def load_gt_ir(
    annotation_path: Path,
    *,
    ir_config: IRValidationConfig | None = None,
) -> tuple[dict[str, Any], IR | ErrorReport]:
    """Load an annotation JSON file, adapt it to ``IR``, and run ``validate_ir``."""
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    adapted = adapt_gt_annotation(raw)
    result = validate_ir(adapted, ir_config)
    return adapted, result


def validate_model_privacy(
    config: AppConfig,
    *,
    allow_logging_providers: bool = False,
) -> None:
    """Enforce Q#17: reject logging free endpoints unless explicitly allowed."""
    if allow_logging_providers:
        return
    models = config.provider_chain.ordered_models()
    for model in models:
        if model.model_id in BLOCKED_PRIVACY_MODELS:
            raise PrivacyPolicyError(
                f"Model '{model.model_id}' logs requests externally and is blocked by Q#17 privacy policy "
                "(pass allow_logging_providers=True only for non-sensitive public data)."
            )


def validate_and_render_gt_overlays(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_GT_OVERLAY_DIR,
    *,
    config: AppConfig | None = None,
    split: Literal["dev", "test", "all"] = "all",
    requested_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate all GT annotations via ``validate_ir`` and render overlays under ``output_dir``."""
    from wireframe_to_code.grounding.preview import draw_ir_overlay
    from wireframe_to_code.preprocess.pipeline import preprocess

    cfg = config or AppConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_dataset(
        data_dir,
        split=split,
        allow_test=True,
        requested_ids=requested_ids,
    )

    items: list[dict[str, Any]] = []
    valid_count = 0
    for rec in records:
        adapted, outcome = load_gt_ir(rec.annotation_path, ir_config=cfg.ir_validation)
        is_valid = isinstance(outcome, IR)
        if is_valid:
            valid_count += 1
            violations_list: list[dict[str, Any]] = []
        else:
            assert isinstance(outcome, ErrorReport)
            violations_list = [v.model_dump(mode="json") for v in outcome.violations]

        preprocessed = preprocess(rec.image_path.read_bytes(), cfg)
        overlay = draw_ir_overlay(preprocessed.image_bytes, adapted["elements"])
        overlay_path = output_dir / f"{rec.sketch_id}_gt_overlay.png"
        overlay.save(overlay_path, format="PNG")

        items.append(
            {
                "sketch_id": rec.sketch_id,
                "split": rec.split,
                "page_type": rec.page_type,
                "difficulty": rec.difficulty,
                "capture": rec.capture,
                "pen": rec.pen,
                "element_count": len(adapted["elements"]),
                "metadata_n_elements": rec.n_elements,
                "valid": is_valid,
                "violation_count": len(violations_list),
                "violations": violations_list,
                "overlay_path": str(overlay_path),
            }
        )

    summary = {
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "total": len(items),
        "valid_count": valid_count,
        "invalid_count": len(items) - valid_count,
        "sketches": items,
    }

    report_json = output_dir / "gt_validation_report.json"
    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Ground-Truth IR Validation & Overlay Report (F-121)",
        "",
        f"Valid: **{valid_count}/{len(items)}**",
        "",
        "| Sketch | Split | Type | Difficulty | Elements | `validate_ir` | Violations | Overlay |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in items:
        status = "PASS" if item["valid"] else f"FAIL ({item['violation_count']})"
        rule_str = ", ".join(v["rule"] for v in item["violations"]) if item["violations"] else "-"
        md_lines.append(
            f"| {item['sketch_id']} | {item['split']} | {item['page_type']} | {item['difficulty']} "
            f"| {item['element_count']} | {status} | {rule_str} | `{Path(item['overlay_path']).name}` |"
        )
    if any(not item["valid"] for item in items):
        md_lines.extend(["", "## Violation Details", ""])
        for item in items:
            if not item["violations"]:
                continue
            md_lines.append(f"### {item['sketch_id']}")
            for v in item["violations"]:
                md_lines.append(f"- `{v['rule']}` ({v.get('element_ids')}): {v.get('message')}")

    report_md = output_dir / "gt_validation_report.md"
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    summary["report_json"] = str(report_json)
    summary["report_md"] = str(report_md)
    return summary
