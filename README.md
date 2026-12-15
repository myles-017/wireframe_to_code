# Wireframe-to-Code: Sketch Image to Tailwind CSS / React Synthesizer

**Wireframe-to-Code** is a three-stage multimodal synthesis pipeline that converts photographed hand-drawn website wireframes into strictly typed, responsive, and WCAG 2.1-aware **React (TypeScript)** functional components styled with **Tailwind CSS**.

Rather than prompting a Vision LLM to emit front-end source code in a single monolithic pass—which frequently causes omitted elements, layout drift, untyped markup, and accessibility defects—the pipeline strictly decouples **probabilistic perception** from **deterministic code construction**: the Vision LLM emits only a closed-vocabulary, Pydantic-validated JSON Intermediate Representation (IR), while layout planning, accessibility injection, and `.tsx` emission execute deterministically in Python.

<p align="center">
  <img src="assets/architecture.png" alt="End-to-end three-stage Wireframe-to-Code architecture" width="100%" />
</p>

## Overview & Pipeline Architecture

1. **Stage 1 — Parsing & Validated IR (`preprocess/`, `grounding/`, `ocr/`, `fusion/`, `ir/`):**
   - **Pre-processing:** Border-aware desk/table cropping, longest-side resize (`≤ 800 px`), soft adaptive illumination normalization (`threshold_mode="soft"`), unsharp masking, and quality-stepped JPEG compression (`Q70 → Q50`, `≤ 200 KB`).
   - **Parallel Perception:** Concurrent Vision-LLM grounding (`temperature=0.0`, 12 wireframe conventions, 2 few-shot examples, `$ref`-free JSON schema + fence-stripping recovery parser) and CPU **EasyOCR** (with `pytesseract` fallback) inside a `ThreadPoolExecutor`.
   - **Fusion & Validation:** Confidence-resolved text fusion (excluding parent containers from leaf OCR stealing), class-wise NMS (`IoU ≥ 0.50`), spatial OCR fallback, area/depth pruning (`min_area=0.001`, `max_depth=4`), and strict Pydantic + geometric validation over a closed 12-type `ElementType` vocabulary and 23 `FUNCTIONAL_TAGS`. Up to **2** schema re-prompts reuse the cached OCR output.
2. **Stage 2 — Deterministic Code Synthesis (`layout/`, `a11y/`, `emit/`):**
   - **Layout Planner:** `lxml`-based recursive row/band splitting, 12-column horizontal snapping, uniform-band CSS Grid (`grid-cols-1 md:grid-cols-N`) vs. asymmetric Flexbox (`flex-col md:flex-row` with `md:w-k/12` + `md:flex-1`), div-decoupled `gap-*`/`p-*` spacing tiers (`1/2/4/6/8`), and `md` (768 px) mobile collapse.
   - **Accessibility-by-Construction:** Rule-based semantic landmarks (`<header>`, `<nav>`, `<main>`, `<footer>`), single `<h1>` with strict sequential headings, `<label htmlFor>` input binding, accessible control names, and a programmatically verified WCAG AA Tailwind palette (`≥ 4.5:1` text, `≥ 3:1` borders).
   - **Template Emitter:** Pure-Python emission of a standalone `GeneratedWireframe` component with typed `Props`/`defaultProps`, automatic `.map()` sub-component extraction for repeated `card`/`li` siblings, inline SVG placeholder data URIs, canonical Tailwind class sorting, and local Prettier + strict `tsc --noEmit` formatting/checking.
3. **Stage 3 — Warm Validation & Bounded IR Self-Healing (`validation/`, `repair/`):**
   - **Warm Runtime:** Reuses a single local Vite dev server (`src/web/validate/`) and dedicated Playwright Chromium worker thread with version-tagged bundle verification (`candidateMeta.ts`).
   - **Multi-Criteria Gate:** Strict `tsc` compile gate → desktop (`1280×800`) and mobile (`375×812`) rendering → local `axe-core` WCAG 2.1 A/AA auditing (severity-weighted, DOM-size-normalized score) → root-normalized 2D `mean_iou` + Sørensen–Dice `dom_similarity` → style-invariant `ViT-B-32` CLIP & SSIM comparison against a neutral grayscale wireframe render.
   - **Bounded Repair:** Zero-LLM deterministic fixes first (missing `alt`, unlabeled input vertical split, `high_contrast_mode`), followed by at most **1** schema-gated LLM `IRPatch` (`update`/`add`/`remove`) verified by a three-way acceptance gate (schema validity, strict metric improvement, and `unaffected_dom_similarity ≥ 0.90`). Hard semantic ceiling: **≤ 4 LLM calls/request** (1 initial + 2 schema re-prompts + 1 repair patch).

<p align="center">
  <img src="assets/validation_loop.png" alt="Stage 3 validation and bounded IR-level self-healing sequence diagram" width="100%" />
</p>

**Key Held-Out Test Highlights** (6 test sketches, pinned `gemini-4-hydrogen`, `repeats=1`):
- **100.0%** strict TypeScript compilation (`tsc --noEmit`), **0.0000** `axe-core` violation score, and **1.000** independent Lighthouse Accessibility score across all 6 test sketches (vs. 16.7% `axe-core` violation share and 0.968 Lighthouse for the single-prompt baseline).
- **0.876** ground-truth Block F1, **1.000** parent-type agreement, **0.892** type accuracy, **0.815** text edit similarity, and **125.8 ± 23.0 ms** deterministic Stage 2 synthesis latency.

---

## Repository Structure

```text
wireframe_to_code/
├── assets/                          # Optimized figures for this README
├── data/                            # 12-sketch wireframe dataset (6 dev / 6 test)
│   ├── sketches/                    # Raw photographed sketches (S01.jpg ... S19.jpg)
│   ├── annotations/                 # Hand-annotated ground-truth IR JSONs (S01.json ... S19.json)
│   ├── metadata.csv                 # Sketch page type, difficulty, pen type, split, element counts
│   ├── split.json                   # Stratified dev/test split definition
│   └── README.md                    # Annotation conventions
├── docs/                            # Architectural specification, roadmap, and GT overlays
│   ├── method.md                    # Pipeline architecture and module design notes
│   ├── ROADMAP.md                   # Phased implementation roadmap and invariants
│   └── overlays/                    # Ground-truth bounding-box overlay visualizations
├── src/                             # Python package, FastAPI service, tests, and local web sandbox
│   ├── pyproject.toml               # Package metadata & pytest configuration (Python >= 3.12)
│   ├── requirements.txt             # Exact-pinned Python dependencies (CPU PyTorch)
│   ├── .env.example                 # Template for GEMINI_API_KEY / OPENROUTER_API_KEY
│   ├── DECISIONS.md                 # Engineering decision and threshold freeze log
│   ├── wireframe_to_code/           # Core Python package
│   │   ├── config.py                # Central Pydantic v2 AppConfig (extra="forbid")
│   │   ├── providers/               # Provider-agnostic ModelChainClient, Gemini & OpenRouter clients
│   │   ├── preprocess/              # Stage 1a: OpenCV/Pillow border-aware crop, normalize, compress
│   │   ├── grounding/               # Stage 1b: Vision-LLM prompt, flat JSON schema, recovery parser
│   │   ├── ocr/ & fusion/           # Stage 1b: EasyOCR/pytesseract channel, IoA fusion, NMS, pruning
│   │   ├── ir/                      # Closed 12-type ElementType vocabulary, tree utils, validate_ir()
│   │   ├── layout/                  # Stage 2: Deterministic lxml Grid/Flex planner & 12-col snapping
│   │   ├── a11y/                    # Stage 2: Semantic landmarks, heading order, labels, WCAG AA palette
│   │   ├── emit/                    # Stage 2: Pure-Python TSX emitter & local Node toolchain wrapper
│   │   ├── validation/              # Stage 3: Warm Vite + Playwright runtime, axe-core, IoU, CLIP/SSIM
│   │   ├── repair/                  # Stage 3: Diagnosis, deterministic fixes, IRPatch & 3-way gate
│   │   ├── pipeline/                # End-to-end Pipeline orchestrator and typed stage contracts
│   │   ├── api/                     # FastAPI service (/health, /v1/config, /v1/generate, /v1/validate-ir)
│   │   ├── evaluation/              # GT checker, dev calibrator, resumable batch runner, Lighthouse, reports
│   │   └── smoke_live.py            # Manual live Vision-LLM connectivity smoke test
│   ├── web/                         # Pinned React 19 / TS 7 / Vite 8 / Tailwind 4 sandbox & preview app
│   └── tests/                       # Unit, integration, contract, and evaluation test suites + fixtures
├── wireframe_article/latex/         # IEEE LaTeX report source (final_report.tex) and figures
└── technical_report.pdf             # Compiled technical report
```

---

## Prerequisites & Installation

### 1. System Requirements
- **Python:** `>= 3.12`
- **Node.js:** Local runtime expected at `src/.tools/node/bin/node` (pinned to Node.js `v26.14.0` LTS in development; see `src/wireframe_to_code/emit/toolchain.py`).
- **Optional OCR Fallback:** `tesseract-ocr` system binary if using the `pytesseract` fallback (primary OCR uses **EasyOCR** on CPU).

### 2. Python Environment Setup
```bash
python3 -m venv src/.venv
source src/.venv/bin/activate
pip install --upgrade pip
pip install -r src/requirements.txt
pip install -e src --no-deps
```
> `src/requirements.txt` specifies `--extra-index-url https://download.pytorch.org/whl/cpu` and exact-pins CPU PyTorch (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`), `pydantic==2.14.4`, `easyocr==1.7.2`, `open_clip_torch==4.2.2`, `playwright==1.65.3`, `fastapi==0.165.1`, and `uvicorn==0.55.0`.

### 3. Local Web Sandbox & Playwright Chromium
Install the exact-pinned Node.js toolchain (`react@19.3.1`, `typescript@7.0.2`, `vite@8.4.1`, `tailwindcss@4.3.5`, `prettier@3.10.2`, `axe-core@4.14.1`, `lighthouse@13.7.0`) and Chromium browser binaries under `src/.cache/playwright`:

```bash
# Ensure a Node.js binary is installed or symlinked at src/.tools/node/bin/node
# (e.g., extract Node.js v26.14.0 into src/.tools/node/ or symlink your local node directory)
mkdir -p src/.tools/node/bin
ln -sf "$(which node)" src/.tools/node/bin/node
ln -sf "$(which npm)" src/.tools/node/bin/npm

# Install web sandbox packages (React, TypeScript, Vite, Tailwind, Prettier, axe-core, Lighthouse)
(cd src/web && npm ci)

# Install Playwright Chromium into the repository cache directory expected by ValidationConfig
PLAYWRIGHT_BROWSERS_PATH="$(pwd)/src/.cache/playwright" playwright install chromium
```

### 4. API Keys Configuration
Copy `src/.env.example` to `src/.env` and populate at least one Vision-LLM provider key (existing environment variables always take precedence over `src/.env`):

```bash
cp src/.env.example src/.env
# Edit src/.env and set GEMINI_API_KEY and/or OPENROUTER_API_KEY
```

The default ordered fallback chain (`strong_to_weak` in `config.py`) is:
`gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.6-flash` → `gemini-3.5-flash-lite` → `google/gemma-4-31b-it:free` → `nvidia/nemotron-3.5-super-vl:free`.

---

## Data Preparation

The curated dataset lives in `data/` and requires no external download:
- **`data/sketches/Sxx.jpg`:** 12 photographed paper wireframes (7 pencil, 5 ballpoint pen) spanning 4 page archetypes (`Landing`, `Form`, `List/blog`, `Dashboard`) and 3 difficulty tiers (`clean`, `medium`, `messy`), totaling 278 annotated elements.
- **`data/annotations/Sxx.json`:** Ground-truth IR JSON files using normalized `bbox = [x, y, w, h]` coordinates in `[0, 1]` relative to the root `page` frame (`root_synthetic: true` for `S18`). See [data/README.md](data/README.md) for labeling rules.
- **`data/split.json` & `data/metadata.csv`:** Stratified 50/50 split separating development sketches (`S01, S03, S06, S08, S13, S19`) from held-out test sketches (`S02, S04, S05, S07, S14, S18`). `evaluation/dataset.py` enforces split isolation programmatically via `SplitViolationError`.

To validate all 12 ground-truth IR annotations against `validate_ir()` and generate bounding-box overlays:
```bash
PYTHONPATH=src python -m wireframe_to_code.evaluation.gt_check --split all
```

---

## Usage / Quick Start

### Run Offline Test Suite
All automated unit and integration tests run offline without touching `src/.env` or making live API calls:
```bash
cd src && pytest
```

### Verify Live Vision-LLM Keys (Smoke Test)
```bash
PYTHONPATH=src python -m wireframe_to_code.smoke_live --provider gemini
# Or test both configured providers on a specific image:
PYTHONPATH=src python -m wireframe_to_code.smoke_live --provider both --image src/tests/fixtures/sketches/synthetic_landing.png
```

### Python API (End-to-End Synthesis)
```python
from pathlib import Path
from wireframe_to_code.config import AppConfig
from wireframe_to_code.pipeline.orchestrator import Pipeline

config = AppConfig().with_overrides({
    "provider_chain": {"pinned_model": "gemini-4-hydrogen"}  # optional: disable fallback
})

with Pipeline(config=config) as pipe:
    result = pipe.run(Path("data/sketches/S01.jpg"))

print("Outcome:", result.outcome, "| Compile OK:", result.validation_report.compile_ok)
print("Axe score:", result.validation_report.axe_score, "| CLIP:", result.validation_report.clip_score)
Path("GeneratedWireframe.tsx").write_text(result.tsx_code, encoding="utf-8")
```

### FastAPI Service
Start the HTTP service (exposing `GET /health`, `GET /v1/config`, `POST /v1/generate`, `POST /v1/generate/json`, and `POST /v1/validate-ir` with OpenAPI docs at `/docs`):
```bash
PYTHONPATH=src uvicorn wireframe_to_code.api.app:app --host 127.0.0.1 --port 8000
```

Submit a sketch via `curl`:
```bash
curl -X POST http://127.0.0.1:8000/v1/generate \
  -F "file=@data/sketches/S01.jpg" \
  -F "pinned_model=gemini-4-hydrogen"
```

### Local Component Preview Sandbox (Offline M1 Fixtures)
Generate the 10 offline fixture components into `src/web/generated/`, run strict `tsc --noEmit`, and inspect them in Vite:
```bash
PYTHONPATH=src python -m wireframe_to_code.emit.m1
(cd src/web && PATH="../.tools/node/bin:$PATH" npm run preview)
```

### Evaluation, Calibration & Reporting CLIs
```bash
# 1. Dev-only threshold calibration sweep (Q#2, Q#7, Q#9, Q#10; enforces dev split)
PYTHONPATH=src python -m wireframe_to_code.evaluation.calibrate --dev-batch-dir src/eval_results/dev_calib

# 2. Resumable held-out test batch (pinned model, fallback disabled, with Lighthouse)
PYTHONPATH=src python -m wireframe_to_code.evaluation.batch \
  --split test \
  --variants proposed baseline \
  --repeats 1 \
  --pinned-model gemini-4-hydrogen \
  --request-timeout 300 \
  --output-dir src/eval_results/test_run

# 3. Generate CSV/LaTeX tables and 5-panel comparison figures from a completed batch
PYTHONPATH=src python -m wireframe_to_code.evaluation.reporting src/eval_results/test_run --variant proposed

# 4. Run interactive 1–5 visual-fidelity review logger
PYTHONPATH=src python -m wireframe_to_code.evaluation.review src/eval_results/test_run --variant proposed
```
> Additional component-removal ablations (`ablation_no_ocr`, `ablation_no_a11y`, `ablation_no_repair`) are also supported via `--variants`.

---

## Results & Benchmarks

All held-out test experiments were executed on the 6 unseen test sketches (`S02, S04, S05, S07, S14, S18`) with `repeats=1`, pinned to **`gemini-4-hydrogen`** (`temperature=0.0`, `thinkingLevel="low"`, 0 failovers), after freezing pre-test thresholds strictly on the 6 dev sketches (`max_axe_score=0.0`, `min_iou=0.05`, `min_clip=0.75`, `min_ssim=0.50`, `min_dom_similarity=0.80`, `min_unaffected_dom_similarity=0.90`).

### Held-Out Test Summary: Proposed vs. Single-Prompt Baseline

| Variant | CLIP | SSIM | Block F1 | Text Sim | Pos IoU | CSR (`tsc`) | DOM Sim | Axe Score ↓ | Viol. Share ↓ | Lighthouse ↑ | Time (s) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed`** | 0.731 ± 0.047 | 0.613 ± 0.072 | 0.876 ± 0.126 | 0.815 ± 0.067 | 0.668 ± 0.101 | **100.0%** | 1.000 ± 0.000 | **0.0000 ± 0.0000** | **0.0%** | **1.000 ± 0.000** | 30.82 ± 11.19 | 12,416 ± 3,482 |
| **`baseline`** | 0.739 ± 0.054 | 0.675 ± 0.048 | — | — | — | **100.0%** | — | 0.0045 ± 0.0111 | 16.7% | 0.968 ± 0.027 | 24.23 ± 12.99 | 2,852 ± 307 |

- **Accessibility (Pillar 3):** `proposed` eliminated every automated violation (`0/6` pages, `1.000` Lighthouse). `baseline` failed `axe-core` on `S02` (`aria-prohibited-attr` on placeholder `<div>` containers, `axe_score=0.0273`) and lost Lighthouse points on 4/6 sketches (`S02` 0.93; `S04`, `S05`, `S18` 0.96 for omitting `<main>`).
- **Ground-Truth Structural Grounding (Pillar 1, `proposed`):** Block Precision `0.925 ± 0.140`, Block Recall `0.834 ± 0.119`, Block F1 `0.876 ± 0.126`, Parent-Type Agreement `1.000 ± 0.000`, Element Type Accuracy `0.892 ± 0.096`, Text Exact Match `0.761 ± 0.134`, Text Edit Similarity `0.815 ± 0.067`, and Position Center Accuracy `0.985 ± 0.010`.
- **Stage Latency Breakdown (Pillar 4):** Pre-processing averaged `146.5 ± 12.6 ms`; the entire deterministic Stage 2 synthesis pipeline (`ir_builder` + `ir_validator` + `layout_planner` + `a11y` + `emitter`) averaged **`125.8 ± 23.0 ms`**; parallel perception (`perception_parallel`) averaged `17.30 ± 11.88 s` (faster than `baseline_llm` at `20.13 ± 13.93 s`); local Playwright/Vite/`axe-core`/CLIP validation averaged `3.84 ± 0.99 s`; and bounded repair (triggered on 5/6 sketches) added `11.30 ± 8.59 s` and `7,434 ± 1,599` tokens per invoked run.

### Per-Sketch Held-Out Breakdown (`proposed`)

| Sketch | Type | Difficulty | CLIP | SSIM | IR IoU | Block F1 | Type Acc | Text Sim | Pos IoU | Axe / LH | Time (s) | Calls | Outcome | Visual (1–5) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S02` | Landing | clean | 0.762 | 0.674 | 0.033 | 0.621 | 0.778 | 0.700 | 0.495 | 0.00 / 1.00 | 24.69 | 2 | fallback | 3 |
| `S04` | Landing | medium | 0.758 | 0.628 | 0.021 | 0.905 | 0.895 | 0.800 | 0.616 | 0.00 / 1.00 | 21.19 | 2 | fallback | 2 |
| `S05` | Landing | messy | 0.729 | 0.517 | 0.068 | 0.941 | 1.000 | 0.867 | 0.664 | 0.00 / 1.00 | 23.55 | 2 | fallback | 4 |
| `S07` | Form | clean | 0.688 | 0.704 | 0.015 | 0.947 | 0.889 | 0.800 | 0.742 | 0.00 / 1.00 | 38.13 | 2 | fallback | 4 |
| `S14` | List/blog | messy | 0.663 | 0.548 | 0.268 | 0.919 | 1.000 | 0.889 | 0.721 | 0.00 / 1.00 | 50.22 | 2 | fallback | 4 |
| `S18` | Dashboard | medium | 0.784 | 0.606 | 0.053 | 0.923 | 0.792 | 0.833 | 0.770 | 0.00 / 1.00 | 27.14 | 1 | accepted | 3 |
| **Mean ± Std** | — | — | **0.731 ± 0.047** | **0.613 ± 0.072** | **0.076 ± 0.096** | **0.876 ± 0.126** | **0.892 ± 0.096** | **0.815 ± 0.067** | **0.668 ± 0.101** | **0.00 / 1.00** | **30.82 ± 11.19** | **1.83 ± 0.41** | **1/6 acc.** | **3.33 ± 0.82** |

### Dev-Set Threshold Calibration & Qualitative Examples

<p align="center">
  <img src="assets/calibration_q10.png" alt="Dev-set validation threshold sweeps for min_iou, min_clip, and min_ssim" width="95%" />
</p>
<p align="center"><em>Dev-set validation gate sweeps (Q#10) across the six dev sketches used to freeze <code>min_iou=0.05</code>, <code>min_clip=0.75</code>, and <code>min_ssim=0.50</code> prior to held-out testing.</em></p>

<p align="center">
  <img src="assets/example_dashboard_s18.png" alt="Held-out Dashboard example S18 progression from sketch to desktop and mobile render" width="100%" />
</p>
<p align="center"><em>Best-scoring held-out example (<code>S18</code>, Dashboard, medium): accepted on call 1 with CLIP 0.784, Block F1 0.923, 0.000 axe-core score, and 1.00 Lighthouse.</em></p>

<p align="center">
  <img src="assets/example_landing_s05.png" alt="Held-out messy Landing example S05 progression from sketch to desktop and mobile render" width="100%" />
</p>
<p align="center"><em>Messy held-out Landing page (<code>S05</code>): Block F1 0.941, Type Accuracy 1.000, Lighthouse 1.00, and 4/5 visual-fidelity score across responsive 3-column and 2-column grids.</em></p>

### Known Limitations
- **Stage 2 leaf-label & placeholder rendering:** Childless `footer` and `list` elements carrying text directly in `label` currently emit empty container tags in `a11y/rules.py`, and empty-label wavy-line `text` elements emit zero-height `<p />` tags (reducing SSIM relative to skeleton-bar outputs).
- **2D rendered IoU sensitivity:** Because `layout/planner.py` emits responsive horizontal widths without explicit vertical `h-*` heights, content-height DOM elements produce low 2D `mean_iou` (`0.015–0.268`), triggering bounded repair on 5/6 test sketches (safely rejected by the three-way gate without regression, but increasing token cost).
- **Evaluation scale & scope:** Held-out testing covers 6 sketches at `repeats=1` (due to daily API quotas on `gemini-4-hydrogen`), component ablations (`no_ocr`, `no_a11y`, `no_repair`) were verified offline only, visual ratings are single-rater (author), and automated `axe-core`/Lighthouse checks cover 10 WCAG 2.1 A/AA criteria while 11 semantic/interactive criteria require manual review (surfaced explicitly in `ValidationReport.wcag_coverage`).

---

## Citation

If you reference this project or technical report, please cite:

```bibtex
@techreport{erkoc2026wireframetocode,
  author      = {Erko\c{c}, Mustafa},
  title       = {Wireframe-to-Code: Sketch Image to Tailwind CSS / React Synthesizer},
  institution = {Department of Computer Engineering, Ankara University},
  address     = {Ankara, T\"{u}rkiye},
  year        = {2026}
}
```
