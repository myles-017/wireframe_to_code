"""P10 diagnosis, IR repair, 3-condition acceptance gate, and M3 fallback tests (offline only)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from wireframe_to_code.a11y.stage import RuleA11yStage
from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig
from wireframe_to_code.emit.stage import RuleEmitterStage
from wireframe_to_code.ir.models import IR
from wireframe_to_code.ir.stage import SchemaIRValidatorStage
from wireframe_to_code.ir.vocabulary import ELEMENT_TYPES
from wireframe_to_code.layout.stage import LxmlLayoutPlannerStage
from wireframe_to_code.ocr.engines import OCRChannelStage
from wireframe_to_code.pipeline.contracts import (
    EmittedComponent,
    PreprocessedImage,
    ValidationReport,
)
from wireframe_to_code.pipeline.orchestrator import Pipeline
from wireframe_to_code.preprocess.pipeline import preprocess
from wireframe_to_code.providers.base import ChainExhaustedError, ProviderServerError, VisionRequest
from wireframe_to_code.providers.chain import CallBudgetTracker
from wireframe_to_code.providers.fake import FakeProvider
from wireframe_to_code.providers.registry import ProviderRegistry
from wireframe_to_code.repair import (
    AXE_RULE_CAUSE_TABLE,
    BoundedRepairStage,
    DefectCause,
    IRPatch,
    IRPatchOp,
    PatchBBox,
    apply_deterministic_fixes,
    apply_ir_patch,
    compute_unaffected_dom_similarity,
    diagnose,
    evaluate_acceptance_gate,
    ir_patch_response_schema,
    parse_ir_patch,
)
from wireframe_to_code.repair.preview import main as repair_preview_main, seed_repairable_ir

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_IR_PATH = FIXTURES_DIR / "ir" / "synthetic_landing.json"
SYNTHETIC_SKETCH_PATH = FIXTURES_DIR / "sketches" / "synthetic_landing.png"


def _load_synthetic_ir() -> dict[str, Any]:
    raw = json.loads(SYNTHETIC_IR_PATH.read_text(encoding="utf-8"))
    validated = IR.model_validate(raw).model_dump(mode="json")
    for el in validated["elements"]:
        if el["id"] == "hero_img_1":
            el["functional_tag"] = "decorative"
    return validated


def _load_preprocessed(cfg: AppConfig | None = None) -> PreprocessedImage:
    return preprocess(SYNTHETIC_SKETCH_PATH.read_bytes(), cfg or AppConfig())


def _fake_chain_config(
    model_ids: list[str] | None = None,
    *,
    direction: str = "strong_to_weak",
    escalate_on_repair: bool = False,
    pinned_model: str | None = None,
) -> AppConfig:
    ids = model_ids or ["fake-strong", "fake-weak"]
    return AppConfig().with_overrides(
        {
            "provider_chain": {
                "direction": direction,
                "pinned_model": pinned_model,
                "models": [
                    ModelConfig(
                        model_id=mid,
                        provider="fake_vision",
                        capabilities=ModelCapabilities(
                            supports_image=True,
                            supports_json_mode=True,
                            supports_json_schema=True,
                        ),
                    ).model_dump()
                    for mid in ids
                ],
            },
            "repair": {"escalate_on_repair": escalate_on_repair},
        }
    )


class _InspectingValidator:
    """Fast offline ValidatorStage computing real IR/TSX metrics without launching Vite/Playwright."""

    def __init__(
        self,
        *,
        force_fail: bool = False,
        target_hero_bbox: tuple[float, float, float, float] = (0.04, 0.22, 0.44, 0.40),
        require_hero_image_for_clip: bool = False,
    ) -> None:
        self.force_fail = force_fail
        self.target_hero_bbox = target_hero_bbox
        self.require_hero_image_for_clip = require_hero_image_for_clip
        self.calls = 0

    def run(
        self,
        component: EmittedComponent,
        ir: dict[str, Any],
        image: PreprocessedImage,
        config: AppConfig,
    ) -> ValidationReport:
        self.calls += 1
        code = component.tsx_code
        els = {str(e["id"]): e for e in (ir.get("elements") or []) if isinstance(e, dict)}

        if "BROKEN_COMPILE" in code:
            return ValidationReport(
                passed=False,
                compile_ok=False,
                compile_diagnostics=["TS2322: Type 'string' is not assignable to type 'number'."],
                check_results={
                    "compile": False,
                    "accessibility": False,
                    "structure": False,
                    "visual": False,
                },
                residual_issues=["Compile failed."],
            )

        axe_violations: list[dict[str, Any]] = []
        # Detect missing/empty alt on non-decorative content image
        for eid, el in els.items():
            if el.get("type") == "image":
                has_label = bool(str(el.get("label") or "").strip())
                is_dec = str(el.get("functional_tag") or "") == "decorative"
                if not has_label and not is_dec:
                    axe_violations.append(
                        {
                            "id": "image-alt",
                            "impact": "critical",
                            "help": "Images must have alternate text",
                            "node_count": 1,
                            "nodes": [{"ir_id": eid, "html": f'<img data-ir-id="{eid}">', "target": [f'[data-ir-id="{eid}"]']}],
                        }
                    )
            if el.get("type") == "input":
                parent_id = el.get("parent_id")
                has_bound_label = any(
                    sib.get("type") == "label"
                    and sib.get("parent_id") == parent_id
                    and bool(str(sib.get("label") or "").strip())
                    for sib in els.values()
                )
                has_self_label = bool(str(el.get("label") or "").strip())
                if not has_bound_label and not has_self_label:
                    axe_violations.append(
                        {
                            "id": "label",
                            "impact": "critical",
                            "help": "Form elements must have labels",
                            "node_count": 1,
                            "nodes": [{"ir_id": eid, "html": f'<input id="in-{eid}" data-ir-id="{eid}">', "target": [f"#in-{eid}"]}],
                        }
                    )

        if config.a11y.dark_landmarks and not config.a11y.high_contrast_mode:
            axe_violations.append(
                {
                    "id": "color-contrast",
                    "impact": "serious",
                    "help": "Elements must meet minimum color contrast ratio thresholds",
                    "node_count": 1,
                    "nodes": [{"ir_id": "header_1", "html": '<header data-ir-id="header_1">', "target": ["header"]}],
                }
            )

        # Nested interactive control check
        for eid, el in els.items():
            pid = el.get("parent_id")
            if el.get("type") in ("input", "button") and pid in els and els[pid].get("type") == "button":
                axe_violations.append(
                    {
                        "id": "nested-interactive",
                        "impact": "serious",
                        "help": "Interactive controls must not be nested",
                        "node_count": 1,
                        "nodes": [
                            {
                                "ir_id": pid,
                                "html": f'<button data-ir-id="{pid}"><input data-ir-id="{eid}" /></button>',
                                "target": [f'[data-ir-id="{pid}"]'],
                            }
                        ],
                    }
                )

        dom_nodes = max(10, len(els) * 2)
        weights = config.validation.axe_severity_weights
        axe_score = round(
            sum(weights.get(v["impact"], 0.2) * v["node_count"] for v in axe_violations) / dom_nodes,
            6,
        )

        # Compute IoU table: hero_img_1 compared against target_hero_bbox; others 0.85.
        iou_table: dict[str, float] = {}
        non_page: list[float] = []
        tx, ty, tw, th = self.target_hero_bbox
        for eid, el in els.items():
            if el.get("type") == "page":
                iou_table[eid] = 1.0
                continue
            b = el["bbox"]
            bx, by, bw, bh = (
                (b["x"], b["y"], b["w"], b["h"])
                if isinstance(b, dict)
                else (b[0], b[1], b[2], b[3])
            )
            if eid == "hero_img_1":
                ix1, iy1 = max(bx, tx), max(by, ty)
                ix2, iy2 = min(bx + bw, tx + tw), min(by + bh, ty + th)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = bw * bh + tw * th - inter
                raw_iou = inter / union if union > 0 else 0.0
                if raw_iou < 0.50:
                    score = round(min(raw_iou * 0.1, config.validation.min_iou * 0.5), 4)
                else:
                    score = round(raw_iou, 4)
            else:
                score = round(config.validation.min_iou + 0.001, 4)
            iou_table[eid] = score
            non_page.append(score)

        mean_iou = (
            round(sum(non_page) / len(non_page), 4)
            if non_page
            else round(config.validation.min_iou + 0.001, 4)
        )

        hero_el = els.get("hero_img_1")
        if self.require_hero_image_for_clip and (hero_el is None or hero_el.get("type") != "image"):
            clip_score = 0.55
        else:
            clip_score = 0.88
        ssim_score = 0.65
        dom_sim = 1.0

        val_cfg = config.validation
        a11y_ok = axe_score <= val_cfg.max_axe_score
        struct_ok = mean_iou >= val_cfg.min_iou and dom_sim >= val_cfg.min_dom_similarity
        vis_ok = clip_score >= val_cfg.min_clip and ssim_score >= val_cfg.min_ssim
        passed = bool(not self.force_fail and a11y_ok and struct_ok and vis_ok)

        residual: list[str] = []
        if not a11y_ok:
            residual.append(f"axe_score={axe_score} > {val_cfg.max_axe_score}")
        if not struct_ok:
            residual.append(f"mean_iou={mean_iou} < {val_cfg.min_iou}")
        if not vis_ok:
            residual.append(f"clip_score={clip_score} < {val_cfg.min_clip}")

        return ValidationReport(
            passed=passed,
            compile_ok=True,
            axe_violations=axe_violations,
            axe_score=axe_score,
            dom_node_count=dom_nodes,
            iou_table=iou_table,
            mean_iou=mean_iou,
            dom_similarity=dom_sim,
            clip_score=clip_score,
            ssim_score=ssim_score,
            check_results={
                "compile": True,
                "accessibility": a11y_ok,
                "structure": struct_ok,
                "visual": vis_ok,
            },
            residual_issues=residual,
        )


# ---------------------------------------------------------------------------
# F-090: Defect-to-cause mapping table
# ---------------------------------------------------------------------------


def test_f090_cause_mapping_table_covers_low_iou_wrong_type_and_axe_rules() -> None:
    ir = _load_synthetic_ir()
    cfg = AppConfig()

    # Case 1: Low IoU on one element -> element_perception_or_planning localized to that element
    rep_low_iou = ValidationReport(
        passed=False,
        compile_ok=True,
        axe_violations=[],
        axe_score=0.0,
        iou_table={"page_1": 1.0, "header_1": 0.88, "hero_img_1": 0.02, "cta_btn_1": 0.82},
        mean_iou=0.61,
        dom_similarity=1.0,
        clip_score=0.85,
        ssim_score=0.62,
    )
    diag_iou = diagnose(rep_low_iou, ir, cfg)
    assert [d.cause for d in diag_iou.defects] == [DefectCause.ELEMENT_PERCEPTION_OR_PLANNING]
    assert diag_iou.defects[0].element_ids == ["hero_img_1"]
    assert diag_iou.localized_element_ids == ["hero_img_1"]
    assert diag_iou.has_llm_repairable_defects is True
    assert diag_iou.has_deterministic_fixes is False

    # Case 2: High IoU + Low CLIP -> perception_wrong_element_type
    rep_wrong_type = ValidationReport(
        passed=False,
        compile_ok=True,
        axe_violations=[],
        axe_score=0.0,
        iou_table={"page_1": 1.0, "header_1": 0.88, "hero_img_1": 0.81, "cta_btn_1": 0.82},
        mean_iou=0.84,
        dom_similarity=1.0,
        clip_score=0.52,
        ssim_score=0.62,
    )
    diag_type = diagnose(rep_wrong_type, ir, cfg)
    assert [d.cause for d in diag_type.defects] == [DefectCause.PERCEPTION_WRONG_ELEMENT_TYPE]
    assert diag_type.has_llm_repairable_defects is True

    # Case 3: Known deterministic axe rules vs LLM-repairable axe rules
    assert AXE_RULE_CAUSE_TABLE["image-alt"] == DefectCause.DETERMINISTIC_A11Y_MISSING_ALT
    assert AXE_RULE_CAUSE_TABLE["label"] == DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT
    assert AXE_RULE_CAUSE_TABLE["color-contrast"] == DefectCause.DETERMINISTIC_A11Y_CONTRAST

    rep_axe = ValidationReport(
        passed=False,
        compile_ok=True,
        axe_violations=[
            {"id": "image-alt", "impact": "critical", "nodes": [{"ir_id": "hero_img_1"}]},
            {"id": "label", "impact": "critical", "nodes": [{"html": '<input id="in-cta_btn_1">'}]},
            {"id": "color-contrast", "impact": "serious", "nodes": [{"ir_id": "header_1"}]},
            {"id": "nested-interactive", "impact": "serious", "nodes": [{"ir_id": "cta_btn_1"}]},
        ],
        axe_score=0.25,
        iou_table={"page_1": 1.0, "hero_img_1": 0.80},
        mean_iou=0.80,
        dom_similarity=1.0,
        clip_score=0.85,
        ssim_score=0.65,
    )
    diag_axe = diagnose(rep_axe, ir, cfg)
    causes = {d.rule_id: (d.cause, d.deterministic) for d in diag_axe.defects}
    assert causes["image-alt"] == (DefectCause.DETERMINISTIC_A11Y_MISSING_ALT, True)
    assert causes["label"] == (DefectCause.DETERMINISTIC_A11Y_UNLABELED_INPUT, True)
    assert causes["color-contrast"] == (DefectCause.DETERMINISTIC_A11Y_CONTRAST, True)
    assert causes["nested-interactive"] == (DefectCause.LLM_REPAIRABLE_A11Y, False)
    assert diag_axe.has_deterministic_fixes is True
    assert diag_axe.has_llm_repairable_defects is True


# ---------------------------------------------------------------------------
# F-091: Deterministic fixes first with ZERO LLM calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule_kind", ["missing_alt", "unlabeled_input", "contrast"])
def test_f091_each_known_axe_rule_fixed_with_zero_llm_calls(rule_kind: str) -> None:
    ir = _load_synthetic_ir()
    base_cfg = _fake_chain_config()
    if rule_kind == "missing_alt":
        for el in ir["elements"]:
            if el["id"] == "hero_img_1":
                el["label"] = None
                el["functional_tag"] = "hero_media"
    elif rule_kind == "unlabeled_input":
        ir["elements"].append(
            {
                "id": "email_input",
                "type": "input",
                "bbox": {"x": 0.52, "y": 0.60, "w": 0.36, "h": 0.12},
                "parent_id": "page_1",
                "label": None,
                "functional_tag": "email",
                "uncertain": False,
                "ocr_confidence": None,
            }
        )
    elif rule_kind == "contrast":
        base_cfg = base_cfg.with_overrides({"a11y": {"dark_landmarks": True}})

    llm_calls: list[VisionRequest] = []

    def fail_if_called(req: VisionRequest, model: ModelConfig) -> str:
        llm_calls.append(req)
        raise AssertionError("LLM must NOT be called when deterministic fixes resolve known axe rules!")

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=fail_if_called))

    validator = _InspectingValidator()
    preprocessed = _load_preprocessed(base_cfg)
    planner = LxmlLayoutPlannerStage()
    a11y = RuleA11yStage()
    emitter = RuleEmitterStage()

    before_comp = emitter.run(a11y.run(planner.run(ir, base_cfg), base_cfg), ir, base_cfg)
    before_rep = validator.run(before_comp, ir, preprocessed, base_cfg)
    assert before_rep.passed is False
    assert before_rep.axe_score is not None and before_rep.axe_score > 0.0

    budget = CallBudgetTracker(base_cfg.budgets)
    stage = BoundedRepairStage(validator=validator, registry=reg)
    outcome = stage.run(
        ir,
        before_rep,
        preprocessed,
        base_cfg,
        call_budget=budget,
        baseline_component=before_comp,
    )

    assert len(llm_calls) == 0
    assert budget.total_used == 0
    assert outcome.repaired is True
    assert outcome.deterministic_applied is True
    assert outcome.llm_patch_applied is False
    assert outcome.validation_report is not None
    assert outcome.validation_report.passed is True
    assert outcome.validation_report.axe_score == 0.0
    assert outcome.component is not None

    if rule_kind == "missing_alt":
        assert "heroImg1Alt" in outcome.component.tsx_code
    elif rule_kind == "unlabeled_input":
        assert 'htmlFor="in-email_input"' in outcome.component.tsx_code
    elif rule_kind == "contrast":
        assert outcome.config_overrides == {"a11y": {"high_contrast_mode": True, "dark_landmarks": False}}
        assert "bg-slate-900" not in outcome.component.tsx_code


# ---------------------------------------------------------------------------
# Q#11 & F-092: IRPatch schema, recovery parser, and <=1 LLM call cap
# ---------------------------------------------------------------------------


def test_q11_ir_patch_schema_is_ref_free_and_recovers_fenced_output() -> None:
    schema = ir_patch_response_schema()
    dumped = json.dumps(schema)
    assert "$ref" not in dumped
    assert "$defs" not in dumped
    for el_type in ELEMENT_TYPES:
        assert el_type in dumped

    fenced = """Here is the minimal patch:
```json
{
  "operations": [
    {
      "op": "update",
      "element_id": "hero_img_1",
      "bbox": {"x": 0.04, "y": 0.22, "w": 0.44, "h": 0.40},
    }
  ]
}
```
Trailing commentary."""
    patch = parse_ir_patch(fenced)
    assert len(patch.operations) == 1
    assert patch.operations[0].op == "update"
    assert patch.operations[0].element_id == "hero_img_1"


def test_f092_llm_repair_call_count_never_exceeds_one() -> None:
    ir = _load_synthetic_ir()
    # Shrink hero_img_1 so IoU fails (< 0.50).
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.10, "h": 0.10}

    cfg = _fake_chain_config()
    seen_requests: list[VisionRequest] = []

    # Return a patch that still leaves a slight defect (forced fail) to verify no 2nd LLM call happens.
    patch_json = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "bbox": {"x": 0.04, "y": 0.22, "w": 0.32, "h": 0.30},
                }
            ]
        }
    )

    def responder(req: VisionRequest, model: ModelConfig) -> str:
        seen_requests.append(req)
        return patch_json

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))

    validator = _InspectingValidator(force_fail=True)
    preprocessed = _load_preprocessed(cfg)
    planner = LxmlLayoutPlannerStage()
    a11y = RuleA11yStage()
    emitter = RuleEmitterStage()
    before_comp = emitter.run(a11y.run(planner.run(ir, cfg), cfg), ir, cfg)
    before_rep = validator.run(before_comp, ir, preprocessed, cfg)

    budget = CallBudgetTracker(cfg.budgets)
    stage = BoundedRepairStage(validator=validator, registry=reg)
    outcome = stage.run(
        ir,
        before_rep,
        preprocessed,
        cfg,
        call_budget=budget,
        baseline_component=before_comp,
    )

    assert len(seen_requests) == 1
    assert budget.used_for("repair_patch") == 1
    assert "hero_img_1" in seen_requests[0].prompt
    assert seen_requests[0].image_bytes == preprocessed.image_bytes
    assert outcome.llm_patch_applied is True

    # Calling stage a second time with the same CallBudgetTracker makes ZERO additional LLM calls.
    outcome_2 = stage.run(
        outcome.ir,
        outcome.validation_report or before_rep,
        preprocessed,
        cfg,
        call_budget=budget,
    )
    assert len(seen_requests) == 1
    assert outcome_2.call_result is None
    assert any("exhausted" in n for n in outcome_2.notes)


# ---------------------------------------------------------------------------
# F-093 & F-094: All three acceptance-gate rejection conditions + retain IR
# ---------------------------------------------------------------------------


def test_f093_f094_condition_i_rejects_schema_invalid_patch_and_retains_ir() -> None:
    ir = _load_synthetic_ir()
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.12, "h": 0.12}
    original_snapshot = copy.deepcopy(ir)

    # Crafted bad patch: x + w = 1.35 > 1.0 (fails validate_ir coordinate_range / containment).
    bad_schema_patch = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "bbox": {"x": 0.55, "y": 0.22, "w": 0.80, "h": 0.40},
                }
            ]
        }
    )
    cfg = _fake_chain_config()
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=bad_schema_patch))

    validator = _InspectingValidator()
    preprocessed = _load_preprocessed(cfg)
    before_comp = RuleEmitterStage().run(
        RuleA11yStage().run(LxmlLayoutPlannerStage().run(ir, cfg), cfg), ir, cfg
    )
    before_rep = validator.run(before_comp, ir, preprocessed, cfg)

    outcome = BoundedRepairStage(validator=validator, registry=reg).run(
        ir, before_rep, preprocessed, cfg, baseline_component=before_comp
    )

    assert outcome.repaired is False
    assert outcome.gate_decisions[-1]["failed_condition"] == "schema_validation"
    assert outcome.ir == original_snapshot  # F-094: previous IR retained unchanged
    assert ir == original_snapshot


def test_f093_f094_condition_ii_rejects_non_improving_patch_and_retains_ir() -> None:
    ir = _load_synthetic_ir()
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.20, "h": 0.20}
    original_snapshot = copy.deepcopy(ir)

    # Crafted bad patch: valid schema & localized, but shrinks hero_img_1 even further so layout error worsens!
    worse_score_patch = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "bbox": {"x": 0.04, "y": 0.22, "w": 0.08, "h": 0.08},
                }
            ]
        }
    )
    cfg = _fake_chain_config()
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=worse_score_patch))

    validator = _InspectingValidator()
    preprocessed = _load_preprocessed(cfg)
    before_comp = RuleEmitterStage().run(
        RuleA11yStage().run(LxmlLayoutPlannerStage().run(ir, cfg), cfg), ir, cfg
    )
    before_rep = validator.run(before_comp, ir, preprocessed, cfg)

    outcome = BoundedRepairStage(validator=validator, registry=reg).run(
        ir, before_rep, preprocessed, cfg, baseline_component=before_comp
    )

    assert outcome.repaired is False
    assert outcome.gate_decisions[-1]["failed_condition"] == "score_improvement"
    assert outcome.ir == original_snapshot  # F-094


def test_f093_f094_condition_iii_rejects_patch_mutating_unaffected_subtrees_and_retains_ir() -> None:
    ir = _load_synthetic_ir()
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.12, "h": 0.12}
    original_snapshot = copy.deepcopy(ir)

    # Crafted bad patch: fixes hero_img_1 (passes condition i & ii!) BUT ALSO deletes nav_1 and mutates header_1/cta_btn_1!
    collateral_damage_patch = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "bbox": {"x": 0.04, "y": 0.22, "w": 0.44, "h": 0.40},
                },
                {"op": "remove", "element_id": "nav_1"},
                {"op": "remove", "element_id": "cta_btn_1"},
                {"op": "update", "element_id": "header_1", "type": "card"},
            ]
        }
    )
    cfg = _fake_chain_config()
    reg = ProviderRegistry.default()
    reg.register(
        "fake_vision",
        FakeProvider(provider_name="fake_vision", default_text=collateral_damage_patch),
    )

    validator = _InspectingValidator()
    preprocessed = _load_preprocessed(cfg)
    before_comp = RuleEmitterStage().run(
        RuleA11yStage().run(LxmlLayoutPlannerStage().run(ir, cfg), cfg), ir, cfg
    )
    before_rep = validator.run(before_comp, ir, preprocessed, cfg)

    outcome = BoundedRepairStage(validator=validator, registry=reg).run(
        ir, before_rep, preprocessed, cfg, baseline_component=before_comp
    )

    assert outcome.repaired is False
    assert outcome.gate_decisions[-1]["failed_condition"] == "unaffected_dom_similarity"
    assert outcome.gate_decisions[-1]["unaffected_dom_similarity"] < 0.90
    assert outcome.ir == original_snapshot  # F-094


# ---------------------------------------------------------------------------
# F-095: Accepted patched IR passes validity gate and re-synthesizes cleanly
# ---------------------------------------------------------------------------


def test_f095_accepted_patch_resynthesizes_and_differs_only_where_patch_applies() -> None:
    ir = _load_synthetic_ir()
    # Mistype hero_img_1 as 'text' with shrunk bbox (low IoU + low CLIP).
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["type"] = "text"
            el["label"] = "Placeholder"
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.14, "h": 0.12}

    good_patch = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "type": "image",
                    "functional_tag": "decorative",
                    "bbox": {"x": 0.04, "y": 0.22, "w": 0.44, "h": 0.40},
                }
            ]
        }
    )
    cfg = _fake_chain_config()
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", default_text=good_patch))

    validator = _InspectingValidator(require_hero_image_for_clip=True)
    preprocessed = _load_preprocessed(cfg)
    before_comp = RuleEmitterStage().run(
        RuleA11yStage().run(LxmlLayoutPlannerStage().run(ir, cfg), cfg), ir, cfg
    )
    before_rep = validator.run(before_comp, ir, preprocessed, cfg)
    assert before_rep.passed is False

    outcome = BoundedRepairStage(validator=validator, registry=reg).run(
        ir, before_rep, preprocessed, cfg, baseline_component=before_comp
    )

    assert outcome.repaired is True
    assert outcome.llm_patch_applied is True
    assert outcome.validation_report is not None
    assert outcome.validation_report.passed is True
    assert outcome.component is not None
    assert outcome.gate_decisions[-1]["unaffected_dom_similarity"] == 1.0

    # Regenerated TSX now has <img data-ir-id="hero_img_1" ... /> while header/nav/CTA stay intact.
    after_tsx = outcome.component.tsx_code
    assert '<img' in after_tsx
    assert 'data-ir-id="hero_img_1"' in after_tsx
    for preserved_snippet in (
        'data-ir-id="header_1"',
        'data-ir-id="nav_1"',
        'data-ir-id="hero_heading_1"',
        'data-ir-id="cta_btn_1"',
    ):
        assert preserved_snippet in before_comp.tsx_code
        assert preserved_snippet in after_tsx


# ---------------------------------------------------------------------------
# F-096 & Q#16: Best-candidate fallback termination + model escalation toggle
# ---------------------------------------------------------------------------


def test_f096_end_to_end_pipeline_forced_failure_returns_best_candidate_and_residual_issues() -> None:
    """When deterministic fix improves axe_score, LLM patch is bad/rejected, and checks still fail,
    Pipeline terminates cleanly returning the deterministic-improved candidate + residual_issues."""
    grounding_elements = [
        {
            k: v
            for k, v in copy.deepcopy(el).items()
            if k not in ("uncertain", "ocr_confidence")
        }
        for el in _load_synthetic_ir()["elements"]
    ]
    for el in grounding_elements:
        if el["id"] == "hero_img_1":
            el["label"] = None
            el["functional_tag"] = "hero_media"  # Deterministic fix will add alt text!
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.12, "h": 0.12}  # Low IoU remains!

    # First LLM call = grounding; second LLM call = bad repair patch (deletes root -> rejected!).
    responses = [
        json.dumps({"elements": grounding_elements}),
        json.dumps({"operations": [{"op": "remove", "element_id": "page_1"}]}),
    ]
    idx = 0

    def responder(req: VisionRequest, model: ModelConfig) -> str:
        nonlocal idx
        out = responses[min(idx, len(responses) - 1)]
        idx += 1
        return out

    cfg = _fake_chain_config()
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))

    class _NoopOCR:
        name = "fake_ocr"

        def recognize(self, image: Any, config: AppConfig) -> list[Any]:
            return []

    validator = _InspectingValidator()
    pipe = Pipeline(
        config=cfg,
        registry=reg,
        ocr=OCRChannelStage(primary=_NoopOCR()),
        validator=validator,
    )

    result = pipe.run(SYNTHETIC_SKETCH_PATH)

    # 1 initial grounding + 1 repair_patch = 2 semantic calls; terminates cleanly!
    assert result.semantic_calls_used == 2
    assert len(result.call_records) == 2
    assert result.call_records[0].purpose == "initial"
    assert result.call_records[1].purpose == "repair_patch"
    # Best candidate is the deterministic-repaired IR (axe_score == 0.0), NOT the rejected root-deleting LLM patch!
    assert "GeneratedWireframe" in result.tsx_code
    assert "heroImg1Alt" in result.tsx_code
    assert result.validation_report.passed is False
    assert result.validation_report.axe_score == 0.0
    assert len(result.validation_report.residual_issues) >= 1


def test_f096_provider_exhaustion_on_repair_terminates_cleanly_with_baseline() -> None:
    ir = _load_synthetic_ir()
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.12, "h": 0.12}

    def failing_responder(req: VisionRequest, model: ModelConfig) -> str:
        raise ProviderServerError("503 down", provider="fake_vision", model_id=model.model_id, status_code=503)

    cfg = _fake_chain_config(["m1", "m2"])
    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=failing_responder))

    validator = _InspectingValidator()
    preprocessed = _load_preprocessed(cfg)
    before_comp = RuleEmitterStage().run(
        RuleA11yStage().run(LxmlLayoutPlannerStage().run(ir, cfg), cfg), ir, cfg
    )
    before_rep = validator.run(before_comp, ir, preprocessed, cfg)

    outcome = BoundedRepairStage(validator=validator, registry=reg).run(
        ir, before_rep, preprocessed, cfg, baseline_component=before_comp
    )

    assert outcome.repaired is False
    assert outcome.ir == ir
    assert outcome.validation_report is not None
    assert len(outcome.validation_report.residual_issues) >= 1
    assert any("ChainExhaustedError" in i for i in outcome.validation_report.residual_issues)


def test_q16_escalate_on_repair_toggle_and_pinned_model_respect() -> None:
    ir = _load_synthetic_ir()
    for el in ir["elements"]:
        if el["id"] == "hero_img_1":
            el["bbox"] = {"x": 0.04, "y": 0.22, "w": 0.12, "h": 0.12}

    good_patch = json.dumps(
        {
            "operations": [
                {
                    "op": "update",
                    "element_id": "hero_img_1",
                    "bbox": {"x": 0.04, "y": 0.22, "w": 0.44, "h": 0.40},
                }
            ]
        }
    )

    called_models: list[str] = []

    def responder(req: VisionRequest, model: ModelConfig) -> str:
        called_models.append(model.model_id)
        return good_patch

    reg = ProviderRegistry.default()
    reg.register("fake_vision", FakeProvider(provider_name="fake_vision", responder=responder))
    validator = _InspectingValidator()

    # 1. Default escalate_on_repair=False under weak_to_strong -> calls weak model first.
    cfg_no_esc = _fake_chain_config(
        ["model-strong", "model-weak"],
        direction="weak_to_strong",
        escalate_on_repair=False,
    )
    prep = _load_preprocessed(cfg_no_esc)
    comp = RuleEmitterStage().run(
        RuleA11yStage().run(LxmlLayoutPlannerStage().run(ir, cfg_no_esc), cfg_no_esc), ir, cfg_no_esc
    )
    rep = validator.run(comp, ir, prep, cfg_no_esc)
    BoundedRepairStage(validator=validator, registry=reg).run(
        ir, rep, prep, cfg_no_esc, baseline_component=comp
    )
    assert called_models[-1] == "model-weak"

    # 2. Opt-in escalate_on_repair=True under weak_to_strong -> escalates to model-strong!
    cfg_esc = _fake_chain_config(
        ["model-strong", "model-weak"],
        direction="weak_to_strong",
        escalate_on_repair=True,
    )
    BoundedRepairStage(validator=validator, registry=reg).run(
        ir, rep, prep, cfg_esc, baseline_component=comp
    )
    assert called_models[-1] == "model-strong"

    # 3. Pinned model (F-115) is strictly respected even when escalate_on_repair=True.
    cfg_pinned = _fake_chain_config(
        ["model-strong", "model-weak"],
        direction="weak_to_strong",
        escalate_on_repair=True,
        pinned_model="model-weak",
    )
    BoundedRepairStage(validator=validator, registry=reg).run(
        ir, rep, prep, cfg_pinned, baseline_component=comp
    )
    assert called_models[-1] == "model-weak"


# ---------------------------------------------------------------------------
# Preview CLI dev-split guard & offline seeding helper
# ---------------------------------------------------------------------------


def test_repair_preview_seed_helper_and_dev_split_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ir = _load_synthetic_ir()
    cfg = AppConfig()
    seeded_ir, note = seed_repairable_ir(0, ir, cfg)
    assert isinstance(IR.model_validate(seeded_ir), IR)
    assert "Seeded" in note

    sketches_dir = tmp_path / "sketches"
    sketches_dir.mkdir()
    sketch_file = sketches_dir / "S_DEV1.png"
    sketch_file.write_bytes(SYNTHETIC_SKETCH_PATH.read_bytes())
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps({"dev": ["S_DEV1"], "test": ["S_TEST1"]}), encoding="utf-8")

    def fake_run_p10_preview(sketch_items: Any, output_dir: Path, *, mode: str) -> dict[str, Any]:
        report_md = output_dir / "report.md"
        output_dir.mkdir(parents=True, exist_ok=True)
        report_md.write_text("# Fake M3 Preview\n", encoding="utf-8")
        return {
            "mode": mode,
            "output_dir": str(output_dir),
            "report_md": str(report_md),
            "sketches": [
                {
                    "sketch_id": "S_DEV1",
                    "repaired": True,
                    "repair_mode": "llm_patch (1 call)",
                    "repair_model": "fake",
                    "unaffected_dom_similarity": 1.0,
                    "before_report": {"axe_score": 0.1, "mean_iou": 0.2},
                    "after_report": {"axe_score": 0.0, "mean_iou": 0.8},
                }
            ],
        }

    monkeypatch.setattr("wireframe_to_code.repair.preview.run_p10_preview", fake_run_p10_preview)
    code = repair_preview_main(
        [
            "--sketches",
            "S_DEV1",
            "--split-file",
            str(split_file),
            "--sketches-dir",
            str(sketches_dir),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0

    with pytest.raises(ValueError, match="held-out test split"):
        repair_preview_main(
            [
                "--sketches",
                "S_TEST1",
                "--split-file",
                str(split_file),
                "--sketches-dir",
                str(sketches_dir),
            ]
        )
