"""Vision-LLM grounding package (P6, F-020–F-024)."""

from wireframe_to_code.grounding.parser import (
    GroundingParseError,
    JSONRecoveryError,
    parse_draft_elements,
    recover_json,
)
from wireframe_to_code.grounding.prompt import (
    FEW_SHOT_EXAMPLES,
    GROUNDING_SYSTEM_PROMPT,
    SKETCHING_CONVENTIONS,
    build_grounding_prompt,
)
from wireframe_to_code.grounding.schema import (
    DraftElement,
    DraftGroundingOutput,
    grounding_response_schema,
)
from wireframe_to_code.grounding.stage import VisionGroundingStage, ground

__all__ = [
    "DraftElement",
    "DraftGroundingOutput",
    "FEW_SHOT_EXAMPLES",
    "GROUNDING_SYSTEM_PROMPT",
    "GroundingParseError",
    "JSONRecoveryError",
    "SKETCHING_CONVENTIONS",
    "VisionGroundingStage",
    "build_grounding_prompt",
    "ground",
    "grounding_response_schema",
    "parse_draft_elements",
    "recover_json",
]
