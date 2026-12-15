"""Style-invariant neutral wireframe view, SSIM, and CLIP visual alignment (F-084 – F-086)."""

from __future__ import annotations

import os
import threading
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

from wireframe_to_code.config import AppConfig
from wireframe_to_code.validation.models import RenderedBox, ViewportRender
from wireframe_to_code.validation.sandbox import resolve_repo_path

_CONTAINER_TAGS = frozenset(
    {"header", "nav", "main", "footer", "section", "article", "aside", "form", "ul", "ol"}
)
_CONTROL_TAGS = frozenset({"button", "input", "textarea", "select", "a"})
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_TEXT_LINE_TAGS = frozenset({"p", "label", "span", "li"})


class VisualEmbeddingScorer(Protocol):
    """Protocol for computing image-pair visual similarity via CLIP embeddings (F-085)."""

    def similarity(self, wireframe_img: Image.Image, sketch_img: Image.Image, config: AppConfig) -> float: ...


def _to_pixel_rect(box: RenderedBox, width: int, height: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(width - 1, int(round(box.norm_x * width))))
    y1 = max(0, min(height - 1, int(round(box.norm_y * height))))
    x2 = max(0, min(width - 1, int(round((box.norm_x + box.norm_w) * width))))
    y2 = max(0, min(height - 1, int(round((box.norm_y + box.norm_h) * height))))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return (x1, y1, x2, y2)


def _draw_text_strokes(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], *, stroke_width: int) -> None:
    x1, y1, x2, y2 = rect
    pad_x = max(2, min(8, (x2 - x1) // 16))
    lx1 = x1 + pad_x
    lx2 = x2 - pad_x
    if lx2 <= lx1 + 2:
        return
    box_h = y2 - y1
    line_count = 1 if box_h < 28 else 2
    for idx in range(line_count):
        frac = 0.5 if line_count == 1 else (0.35 + 0.30 * idx)
        ly = max(y1 + 1, min(y2 - 1, int(round(y1 + box_h * frac))))
        end_x = lx2 if idx == 0 else max(lx1 + 4, lx1 + int(round((lx2 - lx1) * 0.85)))
        draw.line([(lx1, ly), (end_x, ly)], fill=0, width=stroke_width)


def render_wireframe_view(render: ViewportRender, target_size: tuple[int, int]) -> Image.Image:
    """Convert rendered layout geometry into a grayscale, zero-fill wireframe view (F-084).

    Uses only ``render.all_boxes`` (tags, IR IDs, roles, normalized bounds, text presence),
    ignoring CSS colors, fonts, shadows, and decorative fills so style-only changes yield an
    identical image.
    """
    width = max(1, int(target_size[0]))
    height = max(1, int(target_size[1]))
    img = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(img)

    for box in render.all_boxes:
        rect = _to_pixel_rect(box, width, height)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        tag = box.tag.lower()
        is_full_bleed = (
            box.norm_x <= 0.02
            and box.norm_y <= 0.02
            and box.norm_w >= 0.96
            and box.norm_h >= 0.96
        )

        if tag == "img":
            draw.rectangle([x1, y1, x2, y2], outline=0, width=2)
            draw.line([(x1, y1), (x2, y2)], fill=0, width=1)
            draw.line([(x2, y1), (x1, y2)], fill=0, width=1)
        elif tag in _HEADING_TAGS:
            draw.rectangle([x1, y1, x2, y2], outline=0, width=2)
        elif tag in _CONTROL_TAGS or box.role in {"button", "link", "textbox"}:
            draw.rectangle([x1, y1, x2, y2], outline=0, width=2)
        elif tag in _TEXT_LINE_TAGS and box.has_text:
            _draw_text_strokes(draw, rect, stroke_width=2)
        elif tag in _CONTAINER_TAGS or box.ir_id is not None:
            # Skip synthetic unlabeled wrapper divs; outline semantic containers and IR boxes only.
            stroke = 1 if is_full_bleed else 2
            draw.rectangle([x1, y1, x2, y2], outline=0, width=stroke)

    return img


def compute_ssim_score(wireframe_img: Image.Image, sketch_img: Image.Image) -> float:
    """Compute SSIM in [-1, 1] between grayscale wireframe view and preprocessed sketch (F-086)."""
    wf = wireframe_img.convert("L")
    sk = sketch_img.convert("L")
    if wf.size != sk.size:
        wf = wf.resize(sk.size, Image.Resampling.BILINEAR)
    wf_arr = np.asarray(wf, dtype=np.uint8)
    sk_arr = np.asarray(sk, dtype=np.uint8)
    win_size = min(7, wf_arr.shape[0], wf_arr.shape[1])
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        return 1.0 if np.array_equal(wf_arr, sk_arr) else 0.0
    score = float(structural_similarity(wf_arr, sk_arr, data_range=255, win_size=win_size))
    return round(max(-1.0, min(1.0, score)), 4)


class OpenCLIPVisualScorer:
    """Local CPU CLIP (ViT) image similarity scorer backed by ``open-clip-torch`` (F-085, Q#6)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[tuple[str, str, str], tuple[Any, Any]] = {}

    def _get_model(self, config: AppConfig) -> tuple[Any, Any]:
        val_cfg = config.validation
        cache_dir = resolve_repo_path(val_cfg.clip_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = (val_cfg.clip_model_name, val_cfg.clip_pretrained, str(cache_dir))

        with self._lock:
            cached = self._models.get(key)
            if cached is not None:
                return cached

            os.environ.setdefault("HF_HOME", str(cache_dir))
            os.environ.setdefault("HF_HUB_CACHE", str(cache_dir / "hub"))
            import open_clip

            model, _, preprocess_val = open_clip.create_model_and_transforms(
                val_cfg.clip_model_name,
                pretrained=val_cfg.clip_pretrained,
                force_quick_gelu=(val_cfg.clip_pretrained == "openai"),
                device="cpu",
                cache_dir=str(cache_dir),
            )
            model.eval()
            self._models[key] = (model, preprocess_val)
            return model, preprocess_val

    def similarity(
        self,
        wireframe_img: Image.Image,
        sketch_img: Image.Image,
        config: AppConfig,
    ) -> float:
        model, preprocess_val = self._get_model(config)
        t_wf = preprocess_val(wireframe_img.convert("RGB")).unsqueeze(0)
        t_sk = preprocess_val(sketch_img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            emb_wf = model.encode_image(t_wf)
            emb_sk = model.encode_image(t_sk)
            emb_wf = emb_wf / emb_wf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            emb_sk = emb_sk / emb_sk.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cosine = float((emb_wf @ emb_sk.T).item())
        return round(max(-1.0, min(1.0, cosine)), 4)
