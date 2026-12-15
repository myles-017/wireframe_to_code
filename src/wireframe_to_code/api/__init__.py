"""FastAPI service package exposing shared Pydantic contracts (F-005)."""

from wireframe_to_code.api.app import app, create_app
from wireframe_to_code.api.models import ErrorDetail, GenerateSketchRequest, HealthResponse

__all__ = [
    "ErrorDetail",
    "GenerateSketchRequest",
    "HealthResponse",
    "app",
    "create_app",
]
