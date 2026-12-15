"""Shared HTTP contract and capability-flag tests for Gemini and OpenRouter (F-110, F-114)."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from wireframe_to_code.config import AppConfig, ModelCapabilities, ModelConfig
from wireframe_to_code.providers.base import (
    ModelNotFoundError,
    ProviderAuthError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    VisionRequest,
)
from wireframe_to_code.providers.gemini import GeminiProvider
from wireframe_to_code.providers.openrouter import OpenRouterProvider

FIXTURE_IMAGE = (
    Path(__file__).resolve().parent / "fixtures" / "sketches" / "synthetic_landing.png"
)


@dataclass
class FakeServerState:
    status_code: int = 200
    delay_seconds: float = 0.0
    response_body: dict[str, Any] = field(default_factory=dict)
    requests: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def fake_api_server():
    state = FakeServerState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            parsed_body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            state.requests.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": parsed_body,
                }
            )
            if state.delay_seconds > 0:
                time.sleep(state.delay_seconds)

            if state.status_code != 200:
                payload = json.dumps({"error": {"message": f"status {state.status_code}"}}).encode(
                    "utf-8"
                )
            elif ":generateContent" in self.path:
                payload = json.dumps(
                    state.response_body
                    or {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"thought": True, "text": "internal thought"},
                                        {"text": '  {"elements": [{"type": "header"}]} \r\n'},
                                    ]
                                },
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 12,
                            "candidatesTokenCount": 8,
                            "totalTokenCount": 20,
                        },
                    }
                ).encode("utf-8")
            else:
                payload = json.dumps(
                    state.response_body
                    or {
                        "model": parsed_body.get("model", "openrouter-model"),
                        "choices": [
                            {
                                "message": {
                                    "content": '  {"elements": [{"type": "header"}]} \r\n',
                                    "reasoning": "internal reasoning ignored",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 8,
                            "total_tokens": 20,
                        },
                    }
                ).encode("utf-8")

            self.send_response(state.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except BrokenPipeError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, state
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("provider_cls", "model_id", "env_var", "expected_header", "expected_prefix"),
    [
        (GeminiProvider, "gemini-3.8-flash", "GEMINI_API_KEY", "x-goog-api-key", ""),
        (
            OpenRouterProvider,
            "google/gemma-4-31b-it:free",
            "OPENROUTER_API_KEY",
            "authorization",
            "Bearer ",
        ),
    ],
)
def test_provider_contract_happy_path_and_errors(
    fake_api_server: tuple[str, FakeServerState],
    monkeypatch: pytest.MonkeyPatch,
    provider_cls: type[GeminiProvider] | type[OpenRouterProvider],
    model_id: str,
    env_var: str,
    expected_header: str,
    expected_prefix: str,
) -> None:
    base_url, state = fake_api_server
    sentinel_secret = "SECRET-SENTINEL-DO-NOT-LEAK-98765"
    monkeypatch.setenv(env_var, sentinel_secret)

    adapter = provider_cls(base_url=base_url)
    model = ModelConfig(
        model_id=model_id,
        provider=adapter.provider_name,
        api_key_env=env_var,
        capabilities=ModelCapabilities(supports_image=True, supports_json_mode=True),
    )
    image_bytes = FIXTURE_IMAGE.read_bytes()
    req = VisionRequest(
        prompt="Extract wireframe IR elements.",
        image_bytes=image_bytes,
        image_mime_type="image/png",
        json_mode=True,
    )

    resp = adapter.generate(req, model, timeout_seconds=5.0)
    assert resp.text == '{"elements": [{"type": "header"}]}'
    assert resp.provider == adapter.provider_name
    assert resp.model_id == model_id
    assert resp.input_tokens == 12
    assert resp.output_tokens == 8
    assert resp.total_tokens == 20
    assert resp.latency_ms >= 0.0

    recorded = state.requests[-1]
    assert sentinel_secret not in recorded["path"]
    assert recorded["headers"][expected_header] == f"{expected_prefix}{sentinel_secret}"

    # Verify HTTP status mappings never leak the secret
    for status, exc_type in [
        (429, RateLimitError),
        (404, ModelNotFoundError),
        (503, ProviderServerError),
        (401, ProviderAuthError),
    ]:
        state.status_code = status
        with pytest.raises(exc_type) as exc_info:
            adapter.generate(req, model, timeout_seconds=5.0)
        assert sentinel_secret not in str(exc_info.value)

    # Timeout mapping
    state.status_code = 200
    state.delay_seconds = 0.25
    with pytest.raises(ProviderTimeoutError) as timeout_info:
        adapter.generate(req, model, timeout_seconds=0.05)
    assert sentinel_secret not in str(timeout_info.value)

    # Missing env var raises ProviderAuthError naming the env var
    state.delay_seconds = 0.0
    monkeypatch.delenv(env_var, raising=False)
    with pytest.raises(ProviderAuthError, match=env_var):
        adapter.generate(req, model, timeout_seconds=5.0)


def test_capability_flags_shape_requests_per_model() -> None:
    cfg = AppConfig()
    models = {m.model_id: m for m in cfg.provider_chain.models}
    gemini = GeminiProvider()
    openrouter = OpenRouterProvider()

    sample_schema = {
        "type": "object",
        "properties": {"elements": {"type": "array"}},
        "required": ["elements"],
    }
    req = VisionRequest(
        prompt="Parse wireframe.",
        image_bytes=b"png-bytes",
        image_mime_type="image/png",
        json_mode=True,
        response_schema=sample_schema,
    )

    # Gemini 4 Hydrogen: schema + thinkingLevel=low
    hydrogen_payload = gemini.build_payload(req, models["gemini-4-hydrogen"])
    assert hydrogen_payload["generationConfig"]["responseMimeType"] == "application/json"
    assert hydrogen_payload["generationConfig"]["responseSchema"] == sample_schema
    assert hydrogen_payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}

    # Gemini 3.6 Flash: schema, no thinkingConfig
    g36_payload = gemini.build_payload(req, models["gemini-3.6-flash"])
    assert g36_payload["generationConfig"]["responseSchema"] == sample_schema
    assert "thinkingConfig" not in g36_payload["generationConfig"]

    # Gemma 4 31B free: no response_format at all (relies on F-022/F-042)
    gemma_payload = openrouter.build_payload(req, models["google/gemma-4-31b-it:free"])
    assert "response_format" not in gemma_payload
    assert "reasoning" not in gemma_payload

    # Nemotron 3.5 Super VL: json_object fallback + reasoning disabled by default ("off")
    nemotron_payload = openrouter.build_payload(
        req, models["nvidia/nemotron-3.5-super-vl:free"]
    )
    assert nemotron_payload["response_format"] == {"type": "json_object"}
    assert nemotron_payload["reasoning"] == {"enabled": False}

    # Explicit request override flips Nemotron reasoning effort
    effort_req = req.model_copy(update={"reasoning_level": "low"})
    nemotron_low = openrouter.build_payload(
        effort_req, models["nvidia/nemotron-3.5-super-vl:free"]
    )
    assert nemotron_low["reasoning"] == {"effort": "low"}

    # Image capability flag disables inline image attachment when false
    no_img_model = models["gemini-3.5-flash-lite"].model_copy(
        update={"capabilities": ModelCapabilities(supports_image=False)}
    )
    no_img_payload = gemini.build_payload(req, no_img_model)
    assert len(no_img_payload["contents"][0]["parts"]) == 1
