"""Resumable evaluation batch runner and reproducibility record (F-124, F-133, F-115, Q#17, Q#19)."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from wireframe_to_code.config import AppConfig
from wireframe_to_code.evaluation.dataset import (
    DEFAULT_DATA_DIR,
    REPO_ROOT,
    SketchRecord,
    load_dataset,
    load_gt_ir,
    validate_model_privacy,
)
from wireframe_to_code.evaluation.lighthouse import (
    LighthouseAuditor,
    LighthouseResult,
    LocalLighthouseAuditor,
)
from wireframe_to_code.evaluation.metrics import (
    SketchRunMetrics,
    aggregate_run_metrics,
    compute_run_metrics,
)
from wireframe_to_code.evaluation.variants import (
    ALL_VARIANTS,
    VariantName,
    build_pipeline_for_variant,
    run_baseline,
)
from wireframe_to_code.grounding.prompt import GROUNDING_SYSTEM_PROMPT, build_grounding_prompt
from wireframe_to_code.pipeline.contracts import OCRStage, PipelineResult, ValidatorStage
from wireframe_to_code.preprocess.pipeline import ImagePreprocessorStage
from wireframe_to_code.providers.base import PinnedModelUnavailableError
from wireframe_to_code.providers.chain import ModelChainClient
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.repair.prompt import build_repair_prompt
from wireframe_to_code.validation.stage import ValidationStage

DEFAULT_EVAL_PINNED_MODEL = "gemini-4-hydrogen"
DEFAULT_EVAL_REPEATS = 3
DEFAULT_BATCH_OUTPUT_DIR = REPO_ROOT / "src" / "eval_results"


class BatchHaltedOnPinnedModelError(PinnedModelUnavailableError):
    """Raised immediately when the pinned evaluation model hits quota/429/timeout/unavailability."""

    def __init__(
        self,
        message: str,
        *,
        model_id: str,
        provider: str,
        failure_kind: str,
        status_code: int | None = None,
        attempts: list[Any] | None = None,
        completed_runs: int = 0,
        total_runs: int = 0,
        failed_item: str = "",
        output_dir: Path | None = None,
        resume_command: str = "",
    ) -> None:
        super().__init__(
            message,
            model_id=model_id,
            provider=provider,
            failure_kind=failure_kind,
            status_code=status_code,
            attempts=attempts,
        )
        self.completed_runs = completed_runs
        self.total_runs = total_runs
        self.failed_item = failed_item
        self.output_dir = output_dir
        self.resume_command = resume_command


class ReproducibilityRecord(BaseModel):
    """Run-level provenance saved with every evaluation batch (F-133)."""

    run_id: str
    created_at_utc: str
    git_commit: str
    git_dirty: bool
    prompt_version: str
    split: Literal["dev", "test", "all"]
    variants: list[str]
    repeats: int = Field(ge=1)
    pinned_model: str | None
    models_actually_used: list[str] = Field(default_factory=list)
    independent_auditor: str = "lighthouse"
    config_snapshot: dict[str, Any] = Field(default_factory=dict)


def compute_prompt_version() -> str:
    """Return a short deterministic SHA-256 fingerprint of grounding & repair prompts."""
    material = "\n---\n".join(
        [
            GROUNDING_SYSTEM_PROMPT,
            build_grounding_prompt(aspect_ratio=1.0, include_few_shot=True),
            inspect.getsource(build_repair_prompt),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


def read_git_provenance(repo_root: Path = REPO_ROOT) -> tuple[str, bool]:
    """Return ``(short_commit, dirty_flag)`` without failing if git is unavailable."""
    try:
        commit_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "unknown"
        dirty_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else False
        return commit or "unknown", dirty
    except Exception:
        return "unknown", False


def enforce_evaluation_policy(
    config: AppConfig,
    *,
    require_pinned: bool = True,
    allow_logging_providers: bool = False,
) -> None:
    """Enforce F-115 (pinned model) and Q#17 (privacy guard) before starting evaluation."""
    if require_pinned and config.provider_chain.pinned_model is None:
        raise ValueError(
            "Evaluation runs must pin a single model (F-115, e.g. pinned_model='gemini-4-hydrogen'). "
            "Pass require_pinned=False only for explicit multi-model dev comparisons."
        )
    validate_model_privacy(config, allow_logging_providers=allow_logging_providers)


def _save_run_artifacts(
    *,
    item_dir: Path,
    record: SketchRecord,
    raw_bytes: bytes,
    config: AppConfig,
    result: PipelineResult,
    metrics: SketchRunMetrics,
    lighthouse: LighthouseResult | None,
) -> None:
    item_dir.mkdir(parents=True, exist_ok=True)
    (item_dir / f"sketch{record.image_path.suffix or '.jpg'}").write_bytes(raw_bytes)

    preprocessed = ImagePreprocessorStage().run(raw_bytes, config)
    (item_dir / "preprocessed.jpg").write_bytes(preprocessed.image_bytes)

    if result.ir is not None:
        (item_dir / "ir.json").write_text(json.dumps(result.ir, indent=2), encoding="utf-8")
        elements = result.ir.get("elements")
        if isinstance(elements, list) and elements:
            from wireframe_to_code.grounding.preview import draw_ir_overlay

            overlay = draw_ir_overlay(preprocessed.image_bytes, elements)
            overlay.save(item_dir / "ir_overlay.png", format="PNG")

    (item_dir / "component.tsx").write_text(result.tsx_code, encoding="utf-8")
    (item_dir / "defect_report.json").write_text(
        result.validation_report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if lighthouse is not None:
        (item_dir / "lighthouse.json").write_text(
            lighthouse.model_dump_json(indent=2),
            encoding="utf-8",
        )
    (item_dir / "metrics.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
    (item_dir / "_completed.flag").write_text("ok\n", encoding="utf-8")


def _write_batch_outputs(
    output_dir: Path,
    repro: ReproducibilityRecord,
    runs: Sequence[SketchRunMetrics],
) -> dict[str, Any]:
    models_used = sorted(
        {m for r in runs for m in r.pillar4_efficiency.serving_models if m}
    )
    updated_repro = repro.model_copy(update={"models_actually_used": models_used})
    (output_dir / "reproducibility.json").write_text(
        updated_repro.model_dump_json(indent=2),
        encoding="utf-8",
    )
    runs_payload = [r.model_dump(mode="json") for r in runs]
    (output_dir / "runs.json").write_text(json.dumps(runs_payload, indent=2), encoding="utf-8")

    aggregated = aggregate_run_metrics(runs)
    summary = {
        "reproducibility": updated_repro.model_dump(mode="json"),
        "aggregated": aggregated,
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_batch(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_BATCH_OUTPUT_DIR,
    split: Literal["dev", "test", "all"] = "test",
    requested_ids: Sequence[str] | None = None,
    variants: Sequence[VariantName] = ("proposed",),
    repeats: int = DEFAULT_EVAL_REPEATS,
    pinned_model: str | None = DEFAULT_EVAL_PINNED_MODEL,
    require_pinned: bool = True,
    allow_logging_providers: bool = False,
    resume: bool = True,
    retry_errors: bool = False,
    run_lighthouse: bool = True,
    config: AppConfig | None = None,
    registry: ProviderRegistry | None = None,
    model_client: ModelChainClient | None = None,
    validator: ValidatorStage | None = None,
    ocr: OCRStage | None = None,
    lighthouse_auditor: LighthouseAuditor | None = None,
) -> dict[str, Any]:
    """Execute a resumable evaluation batch with strict model pinning and 4-pillar scoring (F-124)."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1.")

    cfg = (config or AppConfig()).with_overrides(
        {"provider_chain": {"pinned_model": pinned_model}} if pinned_model is not None else None
    )
    enforce_evaluation_policy(
        cfg,
        require_pinned=require_pinned,
        allow_logging_providers=allow_logging_providers,
    )

    records = load_dataset(
        data_dir,
        split=split,
        allow_test=(split in {"test", "all"} or requested_ids is not None),
        requested_ids=requested_ids,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    commit, dirty = read_git_provenance()
    repro = ReproducibilityRecord(
        run_id=output_dir.name,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=commit,
        git_dirty=dirty,
        prompt_version=compute_prompt_version(),
        split=split,
        variants=[str(v) for v in variants],
        repeats=repeats,
        pinned_model=cfg.provider_chain.pinned_model,
        independent_auditor="lighthouse" if run_lighthouse else "none",
        config_snapshot=cfg.model_dump(mode="json"),
    )

    gt_cache: dict[str, dict[str, Any]] = {}
    for rec in records:
        adapted, _ = load_gt_ir(rec.annotation_path, ir_config=cfg.ir_validation)
        gt_cache[rec.sketch_id] = adapted

    owns_validator = validator is None
    active_validator: ValidatorStage = validator or ValidationStage(keep_warm=True)
    owns_auditor = run_lighthouse and lighthouse_auditor is None
    active_auditor: LighthouseAuditor | None = (
        lighthouse_auditor if run_lighthouse else None
    )
    if run_lighthouse and active_auditor is None:
        active_auditor = LocalLighthouseAuditor(keep_warm=True)

    reg = registry or ProviderRegistry.default()
    client = model_client or ModelChainClient(cfg.provider_chain, registry=reg)

    all_runs: list[SketchRunMetrics] = []
    total_runs = len(variants) * len(records) * repeats
    completed_before_halt = 0

    try:
        for variant in variants:
            pipe = (
                None
                if variant == "baseline"
                else build_pipeline_for_variant(
                    variant,
                    cfg,
                    registry=reg,
                    model_client=client,
                    validator=active_validator,
                    ocr=ocr,
                )
            )
            for rec in records:
                raw_bytes = rec.image_path.read_bytes()
                gt_ir = gt_cache[rec.sketch_id]
                for rep in range(1, repeats + 1):
                    item_dir = output_dir / variant / rec.sketch_id / f"rep_{rep}"
                    flag_path = item_dir / "_completed.flag"
                    metrics_path = item_dir / "metrics.json"

                    if resume and flag_path.is_file() and metrics_path.is_file():
                        existing = SketchRunMetrics.model_validate_json(
                            metrics_path.read_text(encoding="utf-8")
                        )
                        if not (retry_errors and existing.status == "error"):
                            all_runs.append(existing)
                            completed_before_halt += 1
                            continue

                    item_dir.mkdir(parents=True, exist_ok=True)
                    if hasattr(active_validator, "artifact_dir"):
                        setattr(active_validator, "artifact_dir", item_dir)

                    try:
                        if variant == "baseline":
                            result = run_baseline(
                                raw_bytes,
                                cfg,
                                registry=reg,
                                model_client=client,
                                validator=active_validator,
                            )
                        else:
                            assert pipe is not None
                            result = pipe.run(raw_bytes)
                    except PinnedModelUnavailableError as exc:
                        _write_batch_outputs(output_dir, repro, all_runs)
                        variants_arg = " ".join(variants)
                        skip_lh_flag = " --skip-lighthouse" if not run_lighthouse else ""
                        resume_cmd = (
                            f"src/.venv/bin/python -m wireframe_to_code.evaluation.batch "
                            f"--split {split} --variants {variants_arg} "
                            f"--output-dir {output_dir} --repeats {repeats} "
                            f"--pinned-model {exc.model_id}{skip_lh_flag} --resume"
                        )
                        raise BatchHaltedOnPinnedModelError(
                            f"Batch halted on {variant}/{rec.sketch_id}/rep_{rep}: pinned model "
                            f"'{exc.model_id}' failed ({exc.failure_kind}) after {completed_before_halt}/{total_runs} "
                            f"run(s): {exc}. Resume after quota resets with: {resume_cmd}",
                            model_id=exc.model_id,
                            provider=exc.provider,
                            failure_kind=exc.failure_kind,
                            status_code=exc.status_code,
                            attempts=exc.attempts,
                            completed_runs=completed_before_halt,
                            total_runs=total_runs,
                            failed_item=f"{variant}/{rec.sketch_id}/rep_{rep}",
                            output_dir=output_dir,
                            resume_command=resume_cmd,
                        ) from exc
                    except Exception as exc:
                        err_metrics = SketchRunMetrics(
                            sketch_id=rec.sketch_id,
                            split=rec.split,
                            page_type=rec.page_type,
                            difficulty=rec.difficulty,
                            variant=variant,
                            repeat_index=rep,
                            status="error",
                            outcome="error",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        metrics_path.write_text(err_metrics.model_dump_json(indent=2), encoding="utf-8")
                        flag_path.write_text("error\n", encoding="utf-8")
                        all_runs.append(err_metrics)
                        completed_before_halt += 1
                        _write_batch_outputs(output_dir, repro, all_runs)
                        continue

                    lh_result: LighthouseResult | None = None
                    if active_auditor is not None:
                        if result.validation_report.compile_ok:
                            lh_result = active_auditor.audit(result.tsx_code, cfg)
                        else:
                            lh_result = LighthouseResult(
                                available=False,
                                error="Skipped: TSX compilation failed",
                            )

                    run_metrics = compute_run_metrics(
                        record=rec,
                        variant=variant,
                        repeat_index=rep,
                        result=result,
                        gt_ir=gt_ir,
                        lighthouse=lh_result,
                    )
                    _save_run_artifacts(
                        item_dir=item_dir,
                        record=rec,
                        raw_bytes=raw_bytes,
                        config=cfg,
                        result=result,
                        metrics=run_metrics,
                        lighthouse=lh_result,
                    )
                    all_runs.append(run_metrics)
                    completed_before_halt += 1
                    _write_batch_outputs(output_dir, repro, all_runs)
    finally:
        if owns_validator and hasattr(active_validator, "close"):
            getattr(active_validator, "close")()
        if owns_auditor and active_auditor is not None and hasattr(active_auditor, "close"):
            getattr(active_auditor, "close")()

    return _write_batch_outputs(output_dir, repro, all_runs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run resumable P12 evaluation batch pinned to a single model (F-124, F-133)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BATCH_OUTPUT_DIR / "latest")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--sketches", nargs="*", default=None)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(ALL_VARIANTS),
        default=["proposed", "baseline"],
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_EVAL_REPEATS)
    parser.add_argument("--pinned-model", default=DEFAULT_EVAL_PINNED_MODEL)
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML/JSON AppConfig.")
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Override provider_chain.request_timeout_seconds.",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed artifacts (enabled by default unless --no-resume is passed).",
    )
    resume_group.add_argument("--no-resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--skip-lighthouse", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = AppConfig()
    if args.config is not None:
        if args.config.suffix.lower() in {".yaml", ".yml"}:
            cfg = AppConfig.from_yaml(args.config)
        else:
            cfg = AppConfig.from_json(args.config)
    if args.request_timeout is not None:
        cfg = cfg.with_overrides(
            {"provider_chain": {"request_timeout_seconds": args.request_timeout}}
        )

    try:
        summary = run_batch(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            split=args.split,
            requested_ids=args.sketches,
            variants=args.variants,
            repeats=args.repeats,
            pinned_model=args.pinned_model,
            resume=not args.no_resume,
            retry_errors=args.retry_errors,
            run_lighthouse=not args.skip_lighthouse,
            config=cfg,
        )
    except BatchHaltedOnPinnedModelError as exc:
        print(f"HALTED: {exc}", file=sys.stderr)
        return 2

    print(
        f"Batch complete ({summary['aggregated']['total_runs']} runs) -> {summary['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
