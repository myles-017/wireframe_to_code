# ROADMAP: Sketch-to-Code System

Hand-drawn website wireframe → type-safe React (TypeScript) component with Tailwind CSS.

This roadmap is derived from `method.md` plus two sets of project decisions made afterwards. It contains 91 features (F-001 … F-133), each with a source, an acceptance criterion and exactly one phase.

- **F-001 … F-103** come from `method.md` (the system design).
- **F-110 … F-115** (model provider chain) are project decisions, not in `method.md`.
- **F-120 … F-133** (dataset and evaluation) come from a four-pillar evaluation protocol (visual fidelity, engineering reliability, accessibility, efficiency) plus project decisions. Items marked *suggested* are additions that are not required by any source and can be dropped.

Values that no source specifies are listed in Section 7 as open questions.

**This file and `method.md` are the only inputs the coding AI needs.** Anything useful from prior work (starting values for thresholds) is written into Section 7 below, so no other document has to be read.

---

## 1. Global invariants (apply to every phase)

These are the design rules of the system. Any implementation that breaks one of them is wrong, even if it "works".

1. **The vision LLM never writes code.** It only produces a structured description of the sketch (the IR). All source code comes from the rule-based synthesis engine.
2. **Synthesis is deterministic.** The same IR always yields the same `.tsx` output.
3. **Repairs are made to the IR, never to generated code.** At most one LLM repair patch is allowed per request.
4. **Every LLM call is bounded.** Worst case per request: 1 initial grounding call + 2 schema re-prompts + 1 repair patch.
5. **The loop always terminates with a usable output.** The best candidate so far is kept, and residual issues are reported.
6. **The model interface is provider-agnostic.** No downstream module may depend on a specific LLM provider.
7. **Thresholds are configuration, not constants.** Pruning, tolerance and acceptance values live in one config object.
8. **All IR coordinates are normalized** and tied to the stored original aspect ratio.
9. **API keys are loaded from environment variables or a gitignored `.env` file (`src/.env`), with existing environment variables taking precedence.** `.env` must be listed in `.gitignore`. **Important:** the AI must never read, print, or log the `.env` file, and keys must never be committed, printed, or written to logs or reports.
10. **Automated tests never call a real LLM API.** Use fake providers or recorded responses, so that free-tier quotas are spent only on deliberate runs (calibration, evaluation, manual checks).
11. **Every model call is attributed.** Reports and evaluation outputs always state which model actually answered, because results from different models are not interchangeable.
12. **Human review checkpoints (Section 5) are mandatory stops.** When a phase marks a checkpoint, the coding AI stops and asks the user, as defined there, instead of continuing on its own.

## 2. Tech stack (`method.md` plus the model-access decision)

| Area | Choice |
|---|---|
| Image processing | OpenCV, Pillow |
| Vision LLM | Gemini Flash family, behind a provider-agnostic interface |
| OCR | EasyOCR, with pytesseract as fallback |
| IR schema and API | Pydantic, FastAPI |
| DOM tree | lxml |
| Output | React functional component, TypeScript (strict), Tailwind CSS |
| Build and compile | Vite, `tsc`, a code formatter |
| Rendering and checks | Playwright (headless), axe-core (WCAG 2.1 A and AA), CLIP (ViT image encoder), SSIM |
| Model access (project decision) | Two keys: Google Gemini API and OpenRouter. Default chain: `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` (Gemini key), then `google/gemma-4-31b-it:free` and `nvidia/nemotron-3.5-super-vl:free` (OpenRouter key). Order and direction are configuration. |
| Evaluation | Lighthouse accessibility score as independent cross-check; AChecker if it can be run |

## 3. Pipeline overview (reference for ordering)

```
sketch → [1 Pre-processing]
       → [2 Vision LLM ‖ OCR]  (parallel)
       → [3 Fusion → IR post-processing → schema validation]  (≤2 re-prompts on failure)
       → [4 Layout planner: IR → DOM tree]
       → [5 Accessibility rules]
       → [6 React/TS/Tailwind emitter]
       → [7 Validation: tsc + Vite, Playwright, axe-core, IoU, CLIP, SSIM]
       → [8 Accept, or diagnose → deterministic fixes → ≤1 LLM IR patch → re-synthesize]
       → component + validation report
```

## 4. Feature inventory

Source column = section of `method.md`. Phase column = phase in Section 5 that implements it.

### A. Architecture and cross-cutting

| ID | Feature | Source | Acceptance criterion | Phase |
|---|---|---|---|---|
| F-001 | Pipeline orchestrator connecting all stages in the order of the overview above; built first with stubs, wired for real as phases land | 2 | A single call runs sketch → result; each stage can be swapped for a stub | P0 |
| F-002 | Provider-agnostic vision-LLM interface | 3.2, 5 | A second dummy provider can replace the first by config change only; no downstream code changes | P0 |
| F-003 | Central configuration for all thresholds (pruning, tolerances, acceptance, budgets) | 3.4, 5 | No magic numbers outside config; config can be overridden per request | P0 |

### B. Pre-processing (3.1)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-010 | Resize so the longest side is at most about 800 px; store the original aspect ratio as metadata | Output longest side ≤ limit; metadata present and used for coordinate normalization | P5 |
| F-011 | Crop to the drawn area | Border/background around the sketch is removed on test photos | P5 |
| F-012 | Contrast enhancement via adaptive thresholding to suppress paper texture and shadows | Uneven-lighting test image yields uniform background | P5 |
| F-013 | Unsharp masking to restore thin strokes | Thin-stroke test image keeps strokes visible after step | P5 |
| F-014 | JPEG compression, limited to a level where thin strokes stay legible for OCR; target payload under about 200 KB | Payload size within target; OCR on compressed image is not worse than a set tolerance | P5 |

### C. Vision-LLM grounding (3.2)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-020 | Prompt containing the closed element vocabulary (`header`, `nav`, `button`, `input`, `image`, `text`, `card`, `list`, `footer`, …), sketching conventions (crossed box = image placeholder, wavy line = text) and a few annotated examples | Prompt builder is a tested function; vocabulary is single-sourced with the IR enum | P6 |
| F-021 | JSON-only output constrained by a response schema | Provider call uses the schema; output parses on the happy path | P6 |
| F-022 | JSON recovery parser: fence stripping and brace balancing for malformed output | Test set of fenced/truncated/trailing-text outputs is recovered or fails cleanly | P6 |
| F-023 | Each element carries: type from the closed vocabulary, normalized bounding box, parent reference, optional text label | Output validates against the draft-element model | P6 |
| F-024 | Each element carries a functional tag (for example navigation, form submission) used later for semantic tag selection | Tag present in IR and consumed by F-060 | P6 |

### D. OCR channel and fusion (3.3)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-030 | OCR engine returns strings, boxes and confidences; EasyOCR primary, pytesseract fallback | Fallback is used when the primary fails or is unavailable | P7 |
| F-031 | Assign each OCR box to the draft element with the highest intersection-over-area overlap | Unit tests on synthetic overlaps | P7 |
| F-032 | When vision LLM text and OCR text disagree, choose the label by confidence | Deterministic result on a table of test cases | P7 |
| F-033 | If both are low-confidence, keep the label, mark it `uncertain` in the IR, and store an OCR-confidence score per label | `uncertain` flag set; value reaches the final report | P7 |
| F-034 | Vision LLM and OCR run in parallel | Wall time of the perception step ≈ max of the two, not the sum | P7 |

### E. IR post-processing and schema validation (3.4)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-040 | Class-wise non-maximum suppression and spatial fallback to remove duplicates and recover missed boxes | Duplicate boxes merged; missed-region test case recovered | P7 |
| F-041 | Box pruning: discard boxes below a minimum area and trees beyond a maximum depth; both thresholds configurable | Stray-stroke fixtures removed; thresholds read from config | P7 |
| F-042 | Pydantic models enforce types, closed enumerations and coordinate ranges | Invalid enum or out-of-range coordinate is rejected | P1 |
| F-043 | Each child lies inside its parent within a tolerance | Violating fixture is rejected with the rule named | P1 |
| F-044 | Sibling boxes do not overlap beyond a threshold | Violating fixture is rejected with the rule named | P1 |
| F-045 | Exactly one root element exists | Zero or two roots rejected | P1 |
| F-046 | A failed validation produces a machine-readable list of violated constraints | Error report is JSON, lists each rule and element id | P1 |
| F-047 | The error report is appended to the prompt for a re-run, at most twice | Third failure stops re-prompting; counter is tested | P8 |

### F. Layout planner, IR → DOM tree (3.5)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-050 | Group children of each parent into rows by vertical overlap; order by horizontal position within a row | Fixture with irregular rows groups correctly | P2 |
| F-051 | Gap-based recursive split decides whether a container is a vertical stack or a horizontal band | Fixtures for both cases produce the expected structure | P2 |
| F-052 | Rows with uniform columns become Grid containers; other rows become Flex containers | Both container types appear for matching fixtures | P2 |
| F-053 | Widths and heights are relative values (fractions, `flex-1`, `w-1/2`), never absolute pixels | No `px` size classes in output | P2 |
| F-054 | Div-decoupling: sibling margins and paddings are generated so they do not conflict | Rule check over generated classes finds no conflicting pairs | P2 |
| F-055 | Responsive pass: breakpoint variants collapse horizontal bands to a single column on narrow viewports | Output classes contain the collapse variants | P2 |
| F-056 | Snap sibling alignment and size values to a coarse grid (for example 12 columns) before deriving classes | Irregular-edge fixture and its clean version yield the same layout | P2 |
| F-057 | lxml builds and checks the DOM tree; nodes carry tag name and layout classes only, no source text yet | Tree is well-formed; no text nodes at this stage | P2 |

### G. Accessibility-by-construction rules (3.6)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-060 | Rule table mapping IR element types and functional tags to semantic elements | Table is data, covered by a test for every vocabulary entry | P3 |
| F-061 | Landmarks: `header`, `nav`, `main`, `footer` | Landmarks present when matching elements exist | P3 |
| F-062 | A single `h1`, followed by sequentially nested headings | No skipped levels; exactly one `h1` | P3 |
| F-063 | `button` or `a` for interactive controls | No clickable `div` in output | P3 |
| F-064 | `label` with `htmlFor` for inputs | Every input has a bound label | P3 |
| F-065 | Placeholder images get `alt` derived from the nearest label, or `alt=""` when decorative | Both cases covered by fixtures | P3 |
| F-066 | Interactive controls get accessible names from their labels | No unnamed button or link | P3 |
| F-067 | Colours come only from a fixed palette of Tailwind tokens whose foreground/background pairs are pre-verified for WCAG AA contrast | Palette file includes the verified pairs; emitter cannot use other colours | P3 |

### H. React / TypeScript / Tailwind emitter (3.7)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-070 | Template-based emitter walks the accessible DOM tree and outputs a typed `.tsx` functional component | Output compiles on all fixtures | P4 |
| F-071 | A `Props` interface where text content is parameterized | Interface present and used | P4 |
| F-072 | User-visible strings from the IR go into a typed default-props object, not hard-coded in JSX | No literal user text in JSX | P4 |
| F-073 | Repeated structures (identical sub-trees, such as list items or cards) become sub-components rendered with `.map()` over a typed array | Repeated-card fixture emits one sub-component plus a typed array | P4 |
| F-074 | Tailwind class strings are sorted in a canonical order | Shuffled input classes produce identical output | P4 |
| F-075 | Emitted file passes the TypeScript compiler in strict mode and a formatter | `tsc --strict` has zero errors; formatter is idempotent | P4 |
| F-076 | Determinism: the same IR always produces byte-identical output | Run twice, compare hashes | P4 |

### I. Validation stage (3.8)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-080 | Place the component in a Vite sandbox and compile with `tsc`; a compile failure ends the iteration and the compiler messages become the defect report | Broken fixture ends with diagnostics, no render attempted | P9 |
| F-081 | Playwright renders at desktop and mobile viewports, saves a screenshot, and records each element's bounding rectangle | Screenshots and rect table exist for both viewports | P9 |
| F-082 | axe-core with WCAG 2.1 A and AA rule sets; violations summarized as a severity-weighted score normalized by DOM size | Deleting elements does not lower the normalized score | P9 |
| F-083 | Structure check: IoU between rendered element rectangles and the matching IR boxes (per-element table), plus DOM similarity against the planner output | IoU table produced; structural change lowers DOM similarity | P9 |
| F-084 | Convert the render into a neutral wireframe view (grayscale, outlined boxes, no fills) | Output has no fills; same view for style-only changes | P9 |
| F-085 | Compare the wireframe view with the pre-processed sketch using CLIP embeddings from a ViT image encoder | Score returned in a fixed range | P9 |
| F-086 | SSIM on the box layout, as a second visual-alignment signal | Score returned in a fixed range | P9 |
| F-087 | Structured defect report with five parts: compile diagnostics, axe-core violations with severity, per-element IoU table, CLIP and SSIM scores, overall pass/fail | Report validates against its own Pydantic model | P9 |
| F-088 | Acceptance requires all three checks (accessibility, structure, visual alignment) to pass at the same time | Failing any one check yields overall fail | P9 |

### J. Diagnosis, IR-level repair and acceptance gate (3.9)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-090 | Map defects to causes: low IoU for one element means a perception or planning error for it; low CLIP with high IoU means a perception error such as a wrong element type | Mapping table tested on synthetic defect reports | P10 |
| F-091 | Deterministic fixes first for known axe rules (missing `alt`, unlabeled input, insufficient contrast) by editing the IR or rule table | Each known rule fixed with zero LLM calls | P10 |
| F-092 | For remaining defects, exactly one LLM call with the sketch, the current IR and the localized defect report, returning a minimal JSON patch to the IR | Call count never exceeds 1; patch format is validated | P10 |
| F-093 | Patch acceptance gate: accept only if (i) it passes the Pydantic schema, (ii) it strictly reduces the weighted violation score or the layout error, and (iii) DOM similarity on unaffected subtrees stays above a threshold | Each of the three conditions rejects a crafted bad patch | P10 |
| F-094 | A rejected patch is discarded and the previous IR retained | IR is unchanged after rejection | P10 |
| F-095 | An accepted patched IR passes through the validity gate and is re-synthesized through layout, accessibility and emitter | Regenerated component differs only where the patch applies | P10 |
| F-096 | Best-candidate tracking: if the budget is exhausted or the patch is rejected, return the best candidate so far with residual issues listed; the loop always terminates | Forced-failure test still returns a component and a list of residual issues | P10 |

### K. Non-functional requirements and reporting (`method.md` Section 5 and final output)

| ID | Feature | Acceptance criterion | Phase |
|---|---|---|---|
| F-004 | Final result package: component source plus validation report including residual issues and any `uncertain` labels | Both returned for success and for fallback cases | P11 |
| F-005 | FastAPI exposes the same Pydantic models as the public request and response contract | OpenAPI schema is generated from the same models | P11 |
| F-100 | Model-call bound enforced in code: at most 1 initial call, 2 schema re-prompts and 1 repair patch | Call counter test: no scenario exceeds 4 calls | P11 |
| F-101 | Playwright browser instance and Vite sandbox are kept warm between requests | Second request skips startup cost | P11 |
| F-102 | Per-stage timings and token counts are written to the validation report | Fields present for every stage | P11 |
| F-103 | The report states which WCAG criteria were verified automatically and which need manual review | Both lists present in the report | P11 |

### L. Model provider chain (project decision, not in `method.md`)

These extend F-002 (provider-agnostic interface). Model names were checked against the Gemini API model list and OpenRouter pages in November 2026. They can change, so they live in configuration only.

| ID | Feature | Source | Acceptance criterion | Phase |
|---|---|---|---|---|
| F-110 | Two provider adapters: Google Gemini API (key 1) and OpenRouter (key 2), both accepting an image plus a text prompt and returning text | Project decision | Each adapter passes the same contract test using a fake server; keys are read from environment variables or gitignored `src/.env` (existing environment variables take precedence) | P0 |
| F-111 | Ordered model chain in configuration. Default: `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `google/gemma-4-31b-it:free`, `nvidia/nemotron-3.5-super-vl:free`. Direction (strong → weak or weak → strong) is a config switch. | Project decision | Reversing the direction or removing a model needs no code change | P0 |
| F-112 | Failover to the next model when a model is unavailable: quota or rate-limit error (HTTP 429), provider error, timeout, or a model name that no longer exists (HTTP 404). A model that failed is skipped until its cooldown ends. | Project decision | Simulated 429, 5xx, timeout and 404 each move the call to the next model; skipped model is retried after the cooldown | P0 |
| F-113 | Failover is a transport-level event and does not consume the semantic call budget of F-100 (initial call, 2 schema re-prompts, 1 repair patch). It has its own cap: one attempt per model in the chain. If the whole chain fails, the stage fails with a clear error. | Project decision | Test: 3 failovers followed by a valid answer count as one initial call; exhausted chain raises one clear error | P0 |
| F-114 | Per-model capability flags (image input, JSON mode, JSON-schema enforcement, reasoning control) with output normalization. Where a model cannot enforce the schema (for example Gemma 4 31B free), rely on F-022 and F-042 instead. Where reasoning is on by default (Nemotron 3.5 Super VL), set it through config. | Project decision | Capability table is data; each flag changes the request built for that model | P0 |
| F-115 | Every call records model id, tokens, latency and number of failovers in the report; a run can pin a single model with fallback disabled | Project decision | Report lists the serving model per call; pinned run never calls another model | P11 |

### M. Dataset and evaluation (four-pillar protocol and project decisions)

| ID | Feature | Source | Acceptance criterion | Phase |
|---|---|---|---|---|
| F-120 | Sketch dataset: 30–60 hand-drawn sketches (suggested size) covering page types (landing page, form, list/blog, dashboard), clean and messy drawing, different lighting and capture (photo, scan), varied handwriting; metadata file per sketch | Project decision (size suggested) | Metadata lists page type, capture method and difficulty for every sketch; every category is represented | P12 |
| F-121 | Ground-truth IR for every sketch, annotated by hand and checked visually through an overlay on the sketch | Project decision | Every annotation passes `validate_ir`; user has confirmed the overlays (checkpoint) | P12 |
| F-122 | Split into a development set (prompt and threshold tuning) and a held-out test set that is used only for final evaluation | Project decision | Split file is committed; calibration and prompt-tuning scripts refuse to read the test set | P12 |
| F-123 | Threshold calibration on the development set for the values in open questions 2, 7, 9 and 10, with a script that sweeps candidates and reports the results | Project decision | Script outputs recommended values with supporting plots; chosen values are written into config | P12 |
| F-124 | Batch runner: runs the pipeline over a set with one fixed config and saves per-sketch artifacts (sketch, pre-processed image, IR, `.tsx`, screenshots, defect report, model used) | Project decision | One command produces a complete results folder; a failed sketch does not stop the batch | P12 |
| F-125 | Pillar 1, visual and layout fidelity: CLIP and SSIM against the sketch (reusing F-085 and F-086), plus block, text and position agreement against the ground-truth IR. The colour metric used for screenshot benchmarks is dropped because wireframes carry no colour. | Evaluation protocol (adapted) | All metrics computed per sketch and aggregated | P12 |
| F-126 | Pillar 2, engineering reliability: compilation success rate and DOM structural preservation | Evaluation protocol | Both reported over the test set | P12 |
| F-127 | Pillar 3, accessibility: weighted violation score normalized by DOM size, share of pages with at least one axe-core violation, and Lighthouse accessibility score as an independent cross-check (AChecker if it can be run) | Evaluation protocol | Scores computed per page and aggregated; the independent auditor is named in the results | P12 |
| F-128 | Pillar 4, efficiency: end-to-end latency, per-stage timings, number of model calls, tokens and failovers per sketch. Free tiers cost nothing, so report tokens and calls instead of money. | Evaluation protocol (adapted) | Fields present for each sketch and aggregated | P12 |
| F-129 | Baseline comparison (*suggested*): the same sketches sent in a single prompt asking the same model for React code directly, scored with the same metrics | Suggested | Baseline results table next to the proposed system on the test set | P12 |
| F-130 | Ablations (*suggested, optional*): variants with one component removed (OCR channel, accessibility rules, repair loop), scored with the same metrics | Suggested | One results row per variant | P12 |
| F-131 | Report-ready outputs: a per-sketch comparison figure (sketch, pre-processed image, IR overlay, desktop render, mobile render, key metrics); results tables as CSV and LaTeX; examples chosen to include best, typical and failure cases | Project decision | Figures are high resolution; tables compile in the report; failure cases included | P12 |
| F-132 | Interactive human visual review: a small tool that prints artifact paths, asks the user to confirm or rate, and appends the answer to `reviews/review_log.md`; includes a 1–5 visual-fidelity rating of each final sketch (single rater, stated as a limitation) | Project decision | Review log contains every checkpoint answer; ratings are aggregated | P12 |
| F-133 | Reproducibility record: every run stores config, model ids actually used, date, prompt version and git commit; each sketch is run several times (suggested: 3) and results show mean and spread, because LLM output varies | Project decision (repeat count suggested) | Run folder contains the record; aggregation reports spread | P12 |

Total: 91 features. Every ID appears in exactly one phase.

---

## 5. Human review checkpoints

Some results can only be judged by looking at them. Phases mark such stops with 🔍. At a checkpoint the coding AI follows these rules:

1. **Ask only when needed.** Ask if (a) this is the first time that kind of visual output exists, (b) automated metrics are borderline or contradict each other, or (c) figures are about to be finalized for the report. Do not ask about every run.
2. **Make it easy to answer.** Show the file paths of the images to look at (for example sketch next to render, IR overlay, wireframe view) and ask one specific question, such as "Do the boxes on this overlay match the sketch? (yes / no / which ones are wrong)".
3. **Stop and wait.** Do not continue past a checkpoint until the user answers.
4. **Record the answer** in `reviews/review_log.md` with date, phase, sketch id and the user's words, and use it (for example to adjust thresholds).

## 6. Phases

Order rationale: the deterministic core (IR → code) is built first because it needs no LLM and can be fully tested with hand-written IR fixtures. Perception comes next, then validation, then repair, then hardening.

### P0. Foundations and contracts

- **Covers:** F-001, F-002, F-003, F-110, F-111, F-112, F-113, F-114
- **Tasks:** repository layout; Python and Node tooling; config object; provider interface with the Gemini and OpenRouter adapters and a fake one; model chain with failover and cooldown; capability table per model; orchestrator skeleton calling stubbed stages; fixtures directory for sketches and hand-written IR files.
- **Deliverable:** `pipeline.run(image) → result` works end to end with all stages stubbed.
- **Done when:** swapping providers or reordering the chain needs no code change outside config, simulated failures (429, 5xx, timeout, 404) fail over correctly without consuming the semantic call budget, one manual smoke call per key works with an image and a text prompt, and the stubbed pipeline passes its smoke test.

### P1. IR schema and validation

- **Covers:** F-042, F-043, F-044, F-045, F-046
- **Tasks:** Pydantic IR models with closed enums (single-sourced vocabulary); containment, sibling-overlap and single-root checks; machine-readable error report.
- **Deliverable:** `validate_ir(json) → IR | ErrorReport`.
- **Done when:** a valid fixture passes and one invalid fixture per rule fails with the right rule named.

### P2. Layout planner

- **Covers:** F-050 – F-057
- **Tasks:** row grouping; recursive gap split; Grid/Flex decision; relative sizing; div-decoupling; responsive variants; coarse-grid snapping; lxml tree.
- **Deliverable:** `plan_layout(IR) → DOM tree` with layout classes.
- **Done when:** all layout fixtures match their expected trees, and a noisy version of a fixture yields the same tree as its clean version.

### P3. Accessibility rules

- **Covers:** F-060 – F-067
- **Tasks:** rule table as data; landmarks; heading order; control semantics; label binding; alt text; accessible names; verified colour palette.
- **Deliverable:** `apply_a11y(DOM tree) → DOM tree`.
- **Done when:** every element type in the vocabulary has a covered rule, and all fixtures satisfy the structural checks listed in the acceptance criteria.

### P4. React/TypeScript/Tailwind emitter

- **Covers:** F-070 – F-076
- **Tasks:** templates; Props and default-props generation; repeated-structure extraction with `.map()`; class sorting; strict compile and formatter step; determinism test.
- **Deliverable:** `emit(DOM tree) → .tsx`.
- **Milestone M1 (deterministic core):** hand-written IR fixture → validated → planned → accessible → compiled `.tsx`, with no LLM involved.
- **🔍 Checkpoint:** render the fixtures in a browser and ask the user whether the layouts look like what each fixture is meant to describe (first time layouts are visible).
- **Done when:** every fixture compiles under strict mode and repeated runs are byte-identical.

### P5. Image pre-processing

- **Covers:** F-010 – F-014
- **Tasks:** resize with metadata; crop; adaptive thresholding; unsharp mask; compression with stroke-legibility limit.
- **Deliverable:** `preprocess(photo) → normalized image + metadata`.
- **🔍 Checkpoint:** show before/after images for 3–5 real photos and ask whether thin strokes and handwriting are still legible.
- **Parallel task:** start collecting sketches (F-120) now; real photos are needed here and in P6–P8.
- **Done when:** payload and legibility criteria hold on a set of real phone photos and scans.

### P6. Vision-LLM grounding

- **Covers:** F-020 – F-024
- **Tasks:** prompt builder; schema-constrained call; recovery parser; draft-element model with functional tag.
- **Deliverable:** `ground(image) → draft element list`.
- **🔍 Checkpoint:** draw the returned boxes on 3–5 sketches (IR overlay) and ask whether element types and boxes look right.
- **Done when:** the parser recovers all malformed-output fixtures and the live call returns schema-valid output on sample sketches.

### P7. OCR channel, fusion and IR post-processing

- **Covers:** F-030 – F-034, F-040, F-041
- **Tasks:** OCR with fallback; box assignment; confidence-based resolution; `uncertain` marking; parallel execution; NMS with spatial fallback; box pruning.
- **Deliverable:** `build_ir(image) → candidate IR` (before validation).
- **🔍 Checkpoint:** list fused labels marked `uncertain` next to the sketch crops and ask whether the chosen text is right.
- **Done when:** fusion and post-processing unit tests pass and perception wall time ≈ the slower of the two channels.

### P8. Perception integration and re-prompt loop

- **Covers:** F-047
- **Tasks:** wire P5 → P6/P7 → P1; on validation failure append the error report to the prompt, at most twice.
- **Milestone M2 (sketch → code):** a real sketch produces a compiled `.tsx` without validation or repair.
- **🔍 Checkpoint:** show sketch next to the rendered result for several sketches and ask whether the structure is recognizable.
- **Done when:** the retry cap is enforced by test and M2 works on the sample sketches.

### P9. Validation stage

- **Covers:** F-080 – F-088
- **Tasks:** Vite sandbox and compile gate; Playwright rendering at two viewports; axe-core scoring with DOM-size normalization; IoU and DOM similarity; wireframe view; CLIP and SSIM; five-part defect report; combined pass/fail.
- **Deliverable:** `validate(component, IR, sketch) → defect report`.
- **🔍 Checkpoint:** show the wireframe view next to the sketch for a good and a bad case, and ask whether the pass/fail verdict agrees with the user's own judgment (input for threshold values).
- **Done when:** crafted good and bad components get the expected pass/fail, and removing elements does not improve the accessibility score.

### P10. Diagnosis, repair and acceptance gate

- **Covers:** F-090 – F-096
- **Tasks:** defect-to-cause mapping; deterministic fixes; single LLM patch call; three-condition acceptance gate; reject/retain logic; re-synthesis; best-candidate fallback.
- **Milestone M3 (closed loop):** full pipeline with bounded self-healing.
- **🔍 Checkpoint:** for two or three repaired cases show before and after renders and ask whether the patch improved the result.
- **Done when:** forced-failure and bad-patch tests all terminate with a usable component and a residual-issue list.

### P11. Reporting, API and hardening

- **Covers:** F-004, F-005, F-100, F-101, F-102, F-103, F-115
- **Tasks:** final result package; FastAPI endpoints from the shared models; call-budget enforcement test; warm Playwright/Vite; per-stage timings and token counts; per-call model attribution and single-model pinning; verified-versus-manual WCAG statement.
- **Deliverable:** the complete service.
- **Done when:** no scenario exceeds the call bound, the second request skips startup cost, and the report contains every required field.


### P12. Dataset and evaluation

- **Covers:** F-120 – F-133
- **Start early:** F-120 to F-122 (collecting, annotating and splitting sketches) are manual work and should begin at P5 in parallel. The rest runs after P11.
- **Tasks:** build and annotate the dataset; split it; calibrate thresholds on the development set; batch runner; the four metric pillars; baseline comparison; optional ablations; report-ready figures and tables; interactive review tool; reproducibility record and repeated runs.
- **Model policy for evaluation:** run the final evaluation with one pinned model and fallback disabled (F-115), so the results describe a single model. If you want to compare models, repeat the run per model. A run that mixes models through failover is only for development.
- **🔍 Checkpoints:**
  1. After annotation: show IR overlays on the sketches and ask the user to confirm them (F-121).
  2. After calibration: show borderline cases and ask whether the proposed thresholds agree with the user's judgment (F-123).
  3. Before finalizing figures: show the candidate gallery (best, typical, failure) and ask which to use, then collect the 1–5 fidelity ratings (F-131, F-132).
- **Deliverable:** a results folder with all metrics, tables (CSV and LaTeX), comparison figures and the review log, ready to paste into the final report.
- **Done when:** the test set was run exactly as configured, every metric pillar has numbers, the baseline is compared, the reproducibility record exists, and the user has confirmed the final figures.

---

## 7. Open questions (values no source specifies)

These must be decided before or during the phase named. Do not guess silently; ask the user.

| # | Question | Needed in |
|---|---|---|
| 1 | Exact element vocabulary: `method.md` gives examples ("for example …"), not a final list | P1, P6 |
| 2 | Numeric defaults: minimum box area, maximum tree depth, parent-containment tolerance, sibling-overlap threshold. **Starting values from prior work:** `max_depth = 4` and `min_area = 10%` of the page area. They were tuned for webpage screenshots, so expect to adjust them on sketches. Containment tolerance and sibling overlap have no starting value. | P1, P7 |
| 3 | The coarse grid for snapping: 12 columns is an example; vertical quantization is unspecified | P2 |
| 4 | Breakpoint values and the desktop/mobile viewport sizes | P2, P9 |
| 5 | JPEG quality level, and the OCR-legibility tolerance for compression. **Starting values from prior work:** longest side 800 px, JPEG quality 50%, which gave payloads under about 200 KB. Quality may need to be higher to keep thin strokes legible for OCR. | P5 |
| 6 | The CLIP ViT variant (the vision-LLM models are fixed by F-111) | P6, P9 |
| 7 | Confidence thresholds for "low" OCR and LLM confidence | P7 |
| 8 | The contents of the AA-verified Tailwind colour palette | P3 |
| 9 | Severity weights for the axe-core score. **Starting values from prior work:** Minor 0.1, Moderate 0.2, Serious 0.3, Critical 0.4, with the sum divided by the number of rendered DOM elements. | P9 |
| 10 | Acceptance thresholds for IoU, CLIP, SSIM, and the DOM-similarity threshold for unaffected subtrees | P9, P10 |
| 11 | Format of the IR patch (for example a JSON Patch style) | P10 |
| 12 | The few annotated example sketches for the prompt, and the full list of sketching conventions | P6 |
| 13 | Order and direction of the model chain: the Gemini models are ordered by tier (3.8 Flash is described as the strongest Flash, 3.6 as legacy, 3.5 Flash-Lite as fastest and cheapest), but the relative order of the two OpenRouter free models is unknown. Also, does "`gemini-3.8-flash` / `gemini-3.6-flash`" mean both models in the chain (assumed) or one of them? | P0 |
| 14 | Actual rate limits and daily quotas per model and per key (free-tier values change); needed to set cooldowns | P0 |
| 15 | Thinking/reasoning level for models that support it (Gemini 4 Hydrogen has several levels; Nemotron reasoning is on by default): higher levels cost latency and tokens | P0, P6 |
| 16 | Whether quality-based escalation is wanted (switching to a stronger model when the output is valid but poor). F-112 only fails over on unavailability. | P10 |
| 17 | Privacy: the free Nemotron endpoint logs requests, so sketches containing personal data or faces must not be sent through it | P12 |
| 18 | Definitions for the fine-grained agreement metrics against the ground-truth IR (block, text, position), and whether AChecker can be run locally | P12 |
| 19 | Final dataset size, number of repeated runs per sketch, and which model the final evaluation is pinned to | P12 |

## 8. Coverage check

| Phase | Feature count |
|---|---|
| P0 | 8 |
| P1 | 5 |
| P2 | 8 |
| P3 | 8 |
| P4 | 7 |
| P5 | 5 |
| P6 | 5 |
| P7 | 7 |
| P8 | 1 |
| P9 | 9 |
| P10 | 7 |
| P11 | 7 |
| P12 | 14 |
| **Total** | **91** |

Inventory total = 91. Phase total = 91. No feature is unassigned and none is duplicated.
