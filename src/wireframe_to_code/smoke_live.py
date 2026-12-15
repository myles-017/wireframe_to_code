"""Manual smoke-test CLI verifying live Vision-LLM image+text calls per API key (P0).

Never invoked by automated pytest suites. API keys are loaded from environment variables or
gitignored `src/.env` (with existing environment variables taking precedence).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from wireframe_to_code.config import AppConfig
from wireframe_to_code.env import load_dotenv
from wireframe_to_code.providers.base import ProviderError, VisionRequest
from wireframe_to_code.providers.chain import ChainCallResult, ModelChainClient
from wireframe_to_code.providers.registry import ProviderRegistry

DEFAULT_SYNTHETIC_IMAGE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "sketches"
    / "synthetic_landing.png"
)
DEFAULT_PROMPT = (
    "List the UI wireframe elements visible in this sketch "
    "(e.g. header, nav, image, heading, text, button) in one short sentence."
)


def _select_model_id(config: AppConfig, provider: str, explicit_model: str | None) -> str:
    if explicit_model is not None:
        return explicit_model
    for model in config.provider_chain.ordered_models():
        if model.provider == provider:
            return model.model_id
    raise ValueError(f"No model configured for provider {provider!r}.")


def run_smoke_calls(
    *,
    providers: Sequence[str],
    image_path: Path,
    prompt: str = DEFAULT_PROMPT,
    explicit_model: str | None = None,
    config: AppConfig | None = None,
    registry: ProviderRegistry | None = None,
) -> list[ChainCallResult]:
    """Run one pinned image+text request per selected provider."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Smoke test image not found: {image_path}")

    cfg = config or AppConfig()
    reg = registry or ProviderRegistry.default()
    dotenv_target = (
        Path(cfg.provider_chain.env_file) if cfg.provider_chain.env_file is not None else None
    )
    load_dotenv(dotenv_target, override=False)
    image_bytes = image_path.read_bytes()
    suffix = image_path.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"

    results: list[ChainCallResult] = []
    for provider in providers:
        model_id = _select_model_id(cfg, provider, explicit_model)
        # Ensure explicit models not in default chain can still be pinned cleanly
        known_ids = {m.model_id for m in cfg.provider_chain.models}
        if model_id not in known_ids:
            template = next(
                (m for m in cfg.provider_chain.models if m.provider == provider), None
            )
            if template is None:
                raise ValueError(f"Unknown provider {provider!r} for model {model_id!r}.")
            custom_model = template.model_copy(update={"model_id": model_id})
            chain_cfg = cfg.provider_chain.model_copy(
                update={
                    "models": [*cfg.provider_chain.models, custom_model],
                    "pinned_model": model_id,
                }
            )
        else:
            chain_cfg = cfg.provider_chain.model_copy(update={"pinned_model": model_id})

        model_cfg = chain_cfg.ordered_models()[0]
        if model_cfg.api_key_env and not os.environ.get(model_cfg.api_key_env, "").strip():
            raise RuntimeError(
                f"Missing API key: set {model_cfg.api_key_env} in your environment or in "
                f"src/.env before running smoke check for provider '{provider}'."
            )

        client = ModelChainClient(chain_cfg, registry=reg)
        result = client.call(
            VisionRequest(
                prompt=prompt,
                image_bytes=image_bytes,
                image_mime_type=mime,
            ),
            purpose="initial",
        )
        results.append(result)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one live image+text smoke call per Vision-LLM key."
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openrouter", "both"],
        default="both",
        help="Which provider key(s) to smoke-test (default: both).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional explicit model id (recommended only with a single --provider).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_SYNTHETIC_IMAGE,
        help="Path to image fixture (defaults to synthetic wireframe PNG).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    selected = ["gemini", "openrouter"] if args.provider == "both" else [args.provider]
    if args.model is not None and len(selected) > 1:
        print(
            "Error: --model requires selecting a single --provider (gemini or openrouter).",
            file=sys.stderr,
        )
        return 2

    exit_code = 0
    for provider in selected:
        try:
            results = run_smoke_calls(
                providers=[provider],
                image_path=args.image,
                explicit_model=args.model,
            )
        except (ProviderError, RuntimeError, ValueError, FileNotFoundError) as exc:
            print(f"[{provider}] FAILED: {exc}", file=sys.stderr)
            exit_code = 1
            continue

        for res in results:
            preview = " ".join(res.response.text.split())[:140]
            print(
                f"[{res.serving_provider}] OK | model={res.serving_model_id} | "
                f"latency_ms={res.response.latency_ms:.1f} | "
                f"tokens(in={res.response.input_tokens}, out={res.response.output_tokens}, "
                f"total={res.response.total_tokens}) | "
                f"failovers={res.failover_count} | preview={preview!r}"
            )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
