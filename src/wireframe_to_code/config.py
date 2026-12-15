"""Central configuration models for the wireframe-to-code pipeline (F-003, F-111, F-114)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

ReasoningControlType = Literal[
    "none",
    "gemini_thinking_level",
    "gemini_thinking_budget",
    "openrouter_reasoning",
]
ChainDirection = Literal["strong_to_weak", "weak_to_strong"]


def _deep_merge_dicts(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge dict updates into a copy of base (lists and scalars replace)."""
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


class StrictConfigModel(BaseModel):
    """Base configuration model forbidding unknown keys to surface config mistakes early."""

    model_config = ConfigDict(extra="forbid")


class ModelCapabilities(StrictConfigModel):
    """Per-model capability flags driving payload construction and output normalization."""

    supports_image: bool = True
    supports_json_mode: bool = False
    supports_json_schema: bool = False
    reasoning_control: ReasoningControlType = "none"
    default_reasoning_level: str | None = None


class ModelConfig(StrictConfigModel):
    """Configuration for a single model endpoint in the provider chain."""

    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    api_key_env: str | None = None
    base_url: str | None = None
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    provider_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env_name(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_VAR_NAME_RE.match(value):
            raise ValueError(
                "api_key_env must be an uppercase environment variable name "
                "(e.g. 'GEMINI_API_KEY'), never a raw secret key."
            )
        return value


class CooldownConfig(StrictConfigModel):
    """Transport failure cooldown durations in seconds (Q#14)."""

    rate_limit_seconds: float = Field(default=60.0, ge=0.0)
    server_error_seconds: float = Field(default=30.0, ge=0.0)
    timeout_seconds: float = Field(default=30.0, ge=0.0)
    not_found_disable_for_run: bool = True
    not_found_seconds: float = Field(default=3600.0, ge=0.0)


def default_model_chain() -> list[ModelConfig]:
    """Return the default ordered model chain configured per Q#13 and Q#15."""
    return [
        ModelConfig(
            model_id="gemini-4-hydrogen",
            provider="gemini",
            api_key_env="GEMINI_API_KEY",
            capabilities=ModelCapabilities(
                supports_image=True,
                supports_json_mode=True,
                supports_json_schema=True,
                reasoning_control="gemini_thinking_level",
                default_reasoning_level="low",
            ),
        ),
        ModelConfig(
            model_id="gemini-3.8-flash",
            provider="gemini",
            api_key_env="GEMINI_API_KEY",
            capabilities=ModelCapabilities(
                supports_image=True,
                supports_json_mode=True,
                supports_json_schema=True,
                reasoning_control="gemini_thinking_level",
                default_reasoning_level="low",
            ),
        ),
        ModelConfig(
            model_id="gemini-3.6-flash",
            provider="gemini",
            api_key_env="GEMINI_API_KEY",
            capabilities=ModelCapabilities(
                supports_image=True,
                supports_json_mode=True,
                supports_json_schema=True,
                reasoning_control="none",
                default_reasoning_level=None,
            ),
        ),
        ModelConfig(
            model_id="gemini-3.5-flash-lite",
            provider="gemini",
            api_key_env="GEMINI_API_KEY",
            capabilities=ModelCapabilities(
                supports_image=True,
                supports_json_mode=True,
                supports_json_schema=True,
                reasoning_control="none",
                default_reasoning_level=None,
            ),
        ),
        ModelConfig(
            model_id="google/gemma-4-31b-it:free",
            provider="openrouter",
            api_key_env="OPENROUTER_API_KEY",
            capabilities=ModelCapabilities(
                supports_image=True,
                supports_json_mode=False,
                supports_json_schema=False,
                reasoning_control="none",
                default_reasoning_level=None,
            ),
        ),
        ModelConfig(
            model_id="nvidia/nemotron-3.5-super-vl:free",
            provider="openrouter",
            api_key_env="OPENROUTER_API_KEY",
            capabilities=ModelCapabilities(
                supports_image=True,
                supports_json_mode=True,
                supports_json_schema=False,
                reasoning_control="openrouter_reasoning",
                default_reasoning_level="off",
            ),
        ),
    ]


class ProviderChainConfig(StrictConfigModel):
    """Configuration for the ordered model fallback chain."""

    direction: ChainDirection = "strong_to_weak"
    request_timeout_seconds: float = Field(default=120.0, gt=0.0)
    pinned_model: str | None = None
    env_file: str | None = None
    cooldowns: CooldownConfig = Field(default_factory=CooldownConfig)
    models: list[ModelConfig] = Field(default_factory=default_model_chain, min_length=1)

    def ordered_models(self) -> list[ModelConfig]:
        """Return models ordered by configured direction, or a single pinned model."""
        if self.pinned_model is not None:
            for model in self.models:
                if model.model_id == self.pinned_model:
                    return [model]
            raise ValueError(
                f"Pinned model {self.pinned_model!r} was not found in provider_chain.models."
            )
        if self.direction == "weak_to_strong":
            return list(reversed(self.models))
        return list(self.models)


class BudgetConfig(StrictConfigModel):
    """Semantic LLM call limits per pipeline request (F-100, F-113)."""

    max_initial_calls: int = Field(default=1, ge=1, le=1)
    max_schema_reprompts: int = Field(default=2, ge=0, le=2)
    max_repair_patches: int = Field(default=1, ge=0, le=1)

    @property
    def max_total_semantic_calls(self) -> int:
        return self.max_initial_calls + self.max_schema_reprompts + self.max_repair_patches

    @model_validator(mode="after")
    def _enforce_hard_call_bound(self) -> "BudgetConfig":
        if self.max_total_semantic_calls > 4:
            raise ValueError(
                f"Total semantic LLM call budget ({self.max_total_semantic_calls}) "
                "cannot exceed 4 (1 initial + 2 schema re-prompts + 1 repair patch)."
            )
        return self


class PreprocessConfig(StrictConfigModel):
    """Thresholds for sketch image preprocessing (P5, Q#5, F-010–F-014)."""

    # F-010: longest side cap (px)
    max_longest_side_px: int = Field(default=800, gt=0)
    # F-014 / Q#5: JPEG compression with stroke-legibility floor
    jpeg_quality: int = Field(default=70, ge=1, le=100)
    min_jpeg_quality: int = Field(default=50, ge=1, le=100)
    jpeg_quality_step: int = Field(default=5, ge=1, le=50)
    target_max_bytes: int = Field(default=200_000, gt=0)
    # F-012: adaptive thresholding & contrast normalization
    threshold_mode: Literal["soft", "binary"] = "soft"
    adaptive_block_size: int = Field(default=31, ge=3)
    adaptive_c: float = Field(default=12.0)
    denoise_blur_kernel: int = Field(default=3, ge=0)
    # F-011: crop to drawn area
    crop_enabled: bool = True
    crop_padding_ratio: float = Field(default=0.015, ge=0.0, le=0.25)
    crop_min_component_area_px: int = Field(default=8, ge=1)
    crop_min_component_area_ratio: float = Field(default=2e-5, ge=0.0, le=0.1)
    crop_min_content_ratio: float = Field(default=0.0001, ge=0.0, le=1.0)
    crop_border_ignore_ratio: float = Field(default=0.015, ge=0.0, le=0.15)
    crop_table_dark_delta: float = Field(default=35.0, ge=0.0, le=255.0)
    crop_table_max_area_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    crop_table_band_ratio: float = Field(default=0.12, gt=0.0, le=0.5)
    # F-013: unsharp masking to restore thin strokes
    unsharp_sigma: float = Field(default=1.0, gt=0.0)
    unsharp_amount: float = Field(default=1.2, ge=0.0)
    unsharp_threshold: int = Field(default=3, ge=0, le=255)

    @model_validator(mode="after")
    def _validate_preprocess(self) -> "PreprocessConfig":
        if self.min_jpeg_quality > self.jpeg_quality:
            raise ValueError("min_jpeg_quality must be <= jpeg_quality")
        if self.adaptive_block_size % 2 == 0:
            raise ValueError("adaptive_block_size must be an odd integer >= 3")
        if self.denoise_blur_kernel != 0 and (
            self.denoise_blur_kernel < 3 or self.denoise_blur_kernel % 2 == 0
        ):
            raise ValueError("denoise_blur_kernel must be 0 or an odd integer >= 3")
        return self


class GroundingConfig(StrictConfigModel):
    """Settings for Vision-LLM grounding (P6, F-020–F-024)."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    include_few_shot: bool = True
    strict_schema: bool = True


class IRValidationConfig(StrictConfigModel):
    """Thresholds for IR post-processing and geometric checks (P1, P7)."""

    min_box_area_ratio: float = Field(default=0.001, ge=0.0, le=1.0)
    max_tree_depth: int = Field(default=4, ge=1)
    parent_containment_tolerance: float = Field(default=0.03, ge=0.0, le=1.0)
    sibling_overlap_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    nms_iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    spatial_fallback_min_area_ratio: float = Field(default=0.005, ge=0.0, le=1.0)


class OCRFusionConfig(StrictConfigModel):
    """Thresholds and engine settings for OCR-vs-LLM text fusion (P7, Q#7)."""

    low_ocr_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    low_llm_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    default_llm_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    ocr_overlap_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    easyocr_languages: list[str] = Field(default_factory=lambda: ["en"], min_length=1)
    easyocr_gpu: bool = False
    easyocr_cache_dir: str = Field(default="src/.cache/easyocr", min_length=1)


class LayoutConfig(StrictConfigModel):
    """Grid and viewport settings for deterministic layout planning and rendering (P2, P9)."""

    # Q#3 — coarse grid: horizontal snapping to N columns (Tailwind fractions need N=12).
    grid_columns: int = Field(default=12, ge=1)
    # Q#3 — spacing tiers: gap fraction <= bound[i] maps to token[i]; above the last bound → token[-1].
    spacing_tier_bounds: list[float] = Field(default_factory=lambda: [0.01, 0.03, 0.06, 0.10])
    spacing_tier_tokens: list[int] = Field(default_factory=lambda: [1, 2, 4, 6, 8])
    # Two boxes share a row when vertical overlap > ratio * min(height) (F-050).
    row_overlap_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    # Band → Grid when snapped column widths and gutters each differ by <= this many columns (F-052).
    uniform_span_tolerance: int = Field(default=1, ge=0)
    # Leaf images: pixel aspect >= video_min → aspect-video; >= square_min → aspect-square.
    aspect_video_min: float = Field(default=1.5, gt=0.0)
    aspect_square_min: float = Field(default=0.75, gt=0.0)
    # Q#4 — responsive collapse breakpoint and render viewports (width, height).
    breakpoint: str = Field(default="md", min_length=1)
    breakpoint_px: int = Field(default=768, ge=1)
    desktop_viewport: tuple[int, int] = (1280, 800)
    mobile_viewport: tuple[int, int] = (375, 812)

    @model_validator(mode="after")
    def _check_tiers(self) -> "LayoutConfig":
        bounds = self.spacing_tier_bounds
        if len(self.spacing_tier_tokens) != len(bounds) + 1:
            raise ValueError("spacing_tier_tokens must have exactly one more entry than spacing_tier_bounds")
        if any(b2 <= b1 for b1, b2 in zip(bounds, bounds[1:])):
            raise ValueError("spacing_tier_bounds must be strictly ascending")
        return self


class A11yConfig(StrictConfigModel):
    """Accessibility-rule options (P3, P10). The palette itself is fixed data (Q#8), not configuration."""

    # Optional dark landmark variant: header/footer use bg-slate-900 + text-white (off by default).
    dark_landmarks: bool = False
    # Deterministic contrast-repair override (P10 F-091): forces light surfaces and max-contrast fg tokens.
    high_contrast_mode: bool = False


class RepairConfig(StrictConfigModel):
    """Settings for P10 diagnosis, IR-level repair, and acceptance gating (F-090–F-096, Q#11, Q#16)."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    strict_schema: bool = True
    # Q#16: quality-based escalation (off by default; when True under weak_to_strong, repair uses strong_to_weak).
    escalate_on_repair: bool = False
    score_improvement_epsilon: float = Field(default=1e-6, ge=0.0)


class ValidationConfig(StrictConfigModel):
    """Thresholds and severity weights for render validation and repair gating (P9, P10)."""

    axe_severity_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "minor": 0.1,
            "moderate": 0.2,
            "serious": 0.3,
            "critical": 0.4,
        }
    )
    max_axe_score: float = Field(default=0.0, ge=0.0)
    axe_tags: list[str] = Field(
        default_factory=lambda: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"],
        min_length=1,
    )
    min_iou: float = Field(default=0.05, ge=0.0, le=1.0)
    min_dom_similarity: float = Field(default=0.80, ge=0.0, le=1.0)
    min_clip: float = Field(default=0.75, ge=0.0, le=1.0)
    min_ssim: float = Field(default=0.50, ge=0.0, le=1.0)
    min_unaffected_dom_similarity: float = Field(default=0.90, ge=0.0, le=1.0)
    clip_model_name: str = Field(default="ViT-B-32", min_length=1)
    clip_pretrained: str = Field(default="openai", min_length=1)
    clip_cache_dir: str = Field(default="src/.cache/hf", min_length=1)
    playwright_browsers_dir: str = Field(default="src/.cache/playwright", min_length=1)
    render_timeout_ms: int = Field(default=30_000, gt=0)
    vite_startup_timeout_s: float = Field(default=20.0, gt=0.0)


class AppConfig(StrictConfigModel):
    """Root central configuration object shared across all pipeline stages."""

    provider_chain: ProviderChainConfig = Field(default_factory=ProviderChainConfig)
    budgets: BudgetConfig = Field(default_factory=BudgetConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    grounding: GroundingConfig = Field(default_factory=GroundingConfig)
    ir_validation: IRValidationConfig = Field(default_factory=IRValidationConfig)
    ocr_fusion: OCRFusionConfig = Field(default_factory=OCRFusionConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    a11y: A11yConfig = Field(default_factory=A11yConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    repair: RepairConfig = Field(default_factory=RepairConfig)

    def with_overrides(self, overrides: dict[str, Any] | AppConfig | None) -> AppConfig:
        """Return a new validated AppConfig with per-request overrides applied."""
        if overrides is None:
            return self.model_copy(deep=True)
        if isinstance(overrides, AppConfig):
            return overrides.model_copy(deep=True)
        merged = _deep_merge_dicts(self.model_dump(mode="python"), overrides)
        return AppConfig.model_validate(merged)

    @classmethod
    def from_yaml(cls, path: Path) -> AppConfig:
        """Load and validate AppConfig from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_json(cls, path: Path) -> AppConfig:
        """Load and validate AppConfig from a JSON file."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)
