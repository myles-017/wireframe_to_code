# Proposed Method and System Architecture

## 1. Architectural Vision and Design Philosophy

This work proposes a sketch-to-code system that converts a hand-drawn website wireframe into a type-safe React (TypeScript) component styled with Tailwind CSS utility classes. The central design decision is to separate *perception*, which is probabilistic, from *code construction*, which should be deterministic. The vision language model never writes code. It produces a schema-validated structural description of the sketch, called the Intermediate Representation (IR). All source code is then derived from that IR by a rule-based synthesis engine, and a bounded validation loop checks the rendered result.

The motivation comes from three observations in the literature. First, monolithic prompting of multimodal models fails on layout. Wan et al. [8] report that direct prompting of GPT-4o omitted 85.34% of the visual elements in their motivating study, and Jiang et al. [2] classify the resulting errors as perception failures (omitted or mistyped elements) and planning failures (misplaced elements and flat, incoherent DOM trees). Second, systems that separate grounding from layout planning perform better. ScreenCoder [2] combines model-based grounding with a deterministic layout planner, and LayoutCoder [6] replaces model-based assembly with deterministic fusion. Third, accessibility is rarely treated as a first-class concern. None of the six visual-to-code systems reviewed [1, 2, 5–8] audits WCAG conformance. The two accessibility studies [3, 4] show that post-hoc LLM repair is costly and unreliable: Oyelayo et al. [3] fully fixed fewer than 26% of pages and altered the layout of roughly 30% of them.

The proposed architecture addresses these gaps in four ways.

1. **Sketch-specific parsing.** Existing decomposition methods operate on clean screenshots. DCGen [8] relies on pixel-level separation lines, which are unreliable when strokes are irregular. This work instead has the vision model emit a structured IR and fuses it with an independent OCR channel, so that handwriting errors do not propagate into the layout.
2. **Typed declarative output.** The closest sketch-capable peers emit untyped HTML, CSS and JavaScript [1, 2]. This work emits React/TypeScript and uses the TypeScript compiler as a hard acceptance criterion, following the compile-check idea of DECLARUI [5].
3. **Accessibility by construction.** Template-level rules enforce document-wide WCAG 2.1 invariants during synthesis. This approximates the single-pass compliance that A11yn [4] obtains through reinforcement learning, without retraining a model.
4. **Bounded, IR-level self-healing.** Repairs are made to the IR rather than to the generated code, and the number of LLM repair calls is capped. Regenerated code therefore stays deterministic, and the latency and regression costs reported in [3] are limited.

## 2. End-to-End System Architecture (Overview)

Figure 1 shows the complete pipeline. It has three stages (parsing into an IR, deterministic synthesis, and validation with self-healing) preceded by a light pre-processing step. Figure 2 expands the validation loop.

<!-- [INSERT FIGURE 1: End-to-End System Architecture] -->

**Figure 1.** End-to-end architecture of the proposed sketch-to-code system.

The data flow proceeds as follows.

1. **Pre-processing.** The sketch is cropped, resized, denoised, sharpened and compressed to a payload small enough for low-latency inference.
2. **Parallel perception.** The pre-processed image is sent to the vision LLM, which returns element types, bounding boxes, parent-child hierarchy and text. The same image is sent to an OCR engine, which returns handwritten strings with their own boxes.
3. **IR construction and validation.** The two outputs are fused. Overlapping or spurious boxes are removed, OCR text is assigned to the elements that contain it, and the result is validated against a strict Pydantic schema plus geometric consistency rules. An invalid IR is returned to the vision LLM together with a machine-readable error report, up to two times.
4. **Layout planning.** The validated IR is converted into a DOM tree, and spatial relations are mapped to Flexbox or Grid containers with relative sizing.
5. **Rule-based accessibility.** Semantic landmarks, heading order, label bindings, accessible names and contrast-safe colour tokens are applied to the DOM tree.
6. **Code emission.** The DOM tree is translated into a typed React functional component with Tailwind utility classes.
7. **Validation.** The component is compiled with Vite and `tsc`, rendered headlessly in Playwright, and checked with axe-core, bounding-box IoU against the IR, and CLIP and SSIM similarity against the sketch.
8. **Acceptance or repair.** If all thresholds are met, the component is returned with a validation report. Otherwise a diagnosis step applies deterministic fixes to the IR and, if necessary, requests at most one targeted LLM patch. The patched IR passes through a validity gate and is re-synthesized. If the budget is exhausted or the patch is rejected, the best candidate so far is returned with its residual issues listed.

<!-- [INSERT FIGURE 2: Validation and Self-Healing Loop (Sequence Diagram)] -->

**Figure 2.** Sequence of interactions in the validation and self-healing stage.

## 3. Module-by-Module Detailed Design

### 3.1 Image Pre-processing

**Input and output.** The input is a raw photograph or scan of a sketch, and the output is a normalized image. The image is resized so that its longest side is at most about 800 px, converted to a contrast-enhanced version, and compressed.

**Mechanism.** OpenCV and Pillow perform cropping to the drawn area, adaptive thresholding to suppress paper texture, unsharp masking to restore thin strokes, and JPEG compression. The original aspect ratio is stored as metadata, because all IR coordinates are normalized to it.

**Design rationale.** Shaikh [1] shows that client-side resizing and compression cut payloads by 70–85% to under 200 KB, which reduces upload and inference time. This work keeps the compression but adds contrast normalization, because hand-drawn input has uneven contrast and shadows that would otherwise reach the model. Compression is limited to a level at which thin strokes remain legible. Over-compression would damage the OCR channel.

### 3.2 Vision-LLM Grounding

**Input and output.** The input is the normalized image. The output is a draft list of UI elements, each with a type from a closed vocabulary (for example `header`, `nav`, `button`, `input`, `image`, `text`, `card`, `list`, `footer`), a normalized bounding box, a parent reference and an optional text label.

**Mechanism.** A vision LLM from the Gemini Flash family is prompted with the element vocabulary, a description of the sketching conventions (for example, a crossed box denotes an image placeholder, a wavy line denotes text), and a few annotated examples. The model is asked to return JSON only, constrained by the response schema. A fence-stripping and brace-balancing JSON recovery parser, adapted from [1], handles malformed output. Each element also carries a functional tag (for example, navigation, form submission), which later drives semantic tag selection. This tag follows the component-functionality labelling used by DECLARUI [5]. The model interface is provider-agnostic, so a rate-limited provider can be replaced by another one without changing downstream modules.

**Design rationale.** Asking for structure instead of code removes the long-output failure mode that causes omissions in monolithic prompting [8]. A closed vocabulary makes the output checkable. The alternative of a trained structure predictor, as in UICopilot [7], needs large paired datasets that do not exist for sketches. The alternative of zero-shot detectors such as Grounding DINO with SAM [5] adds heavy dependencies and is tuned for photographic or screen imagery. A single prompted vision LLM keeps latency within a few seconds and requires no training.

### 3.3 OCR Channel and Fusion

**Input and output.** The input is the normalized image together with the draft element list. The output is the same list with text labels replaced by fused text and with an OCR-confidence score per label.

**Mechanism.** EasyOCR (with pytesseract as a fallback) returns recognized strings with boxes and confidences. Each OCR box is assigned to the draft element with the highest intersection-over-area overlap. When the vision LLM and OCR disagree, the label is chosen by confidence. If both are low, the label is retained but marked `uncertain` in the IR and surfaced in the final report.

**Design rationale.** Vision LLMs can paraphrase or hallucinate short handwritten labels, while OCR engines misread cursive text but do not invent content. Using two independent channels and recording disagreement gives a defensible text value and an explicit uncertainty marker. A single-channel design would be simpler, but it would silently pass errors into user-visible button and heading text.

### 3.4 IR Post-processing and Schema Validation

**Input and output.** The input is the fused element list. The output is a validated IR tree (JSON), or a structured error report that triggers re-prompting.

**Mechanism.** Post-processing has three steps. (i) Class-wise non-maximum suppression and a spatial fallback remove duplicate and missed boxes, following ScreenCoder [2]. (ii) Box pruning discards boxes below a minimum area and trees beyond a maximum depth, following UICopilot [7], which removes stray strokes. (iii) Pydantic models enforce types, closed enumerations, coordinate ranges, that each child lies inside its parent (within a tolerance), that sibling boxes do not overlap beyond a threshold, and that exactly one root exists. FastAPI exposes the same models as the public request and response contract. A failed validation produces a list of violated constraints, which is appended to the prompt for a re-run. This is allowed at most twice.

**Design rationale.** Schema validation turns perception errors into explicit, machine-readable failures before they reach the synthesis stage, where they would be much more expensive to diagnose. Pruning thresholds are exposed as configuration because noisy sketches need different values from clean screenshots, a sensitivity that Wan et al. [8] also report for separation-line thresholds. The re-prompt limit prevents unbounded loops at this stage.

### 3.5 Layout Planner (IR to DOM Tree)

**Input and output.** The input is the validated IR. The output is a DOM tree in which each node carries a tag name and a set of layout classes, with no source text yet.

**Mechanism.** For each parent, children are grouped into rows by vertical overlap and ordered by horizontal position within each row. A gap-based recursive split, in the spirit of the layout-tree construction in LayoutCoder [6], determines whether the container is a vertical stack or a horizontal band. Rows with uniform columns become Grid containers, and other rows become Flex containers. Widths and heights are derived as relative values (fractions, `flex-1`, `w-1/2`) rather than absolute pixels. Following the div-decoupling constraints of [6], sibling margins and paddings are generated so that they do not conflict. A responsive pass adds breakpoint variants that collapse horizontal bands to a single column on narrow viewports. lxml is used to build and check the tree.

**Design rationale.** Wan et al. [8] observed that model-based assembly can reorient elements, and ScreenCoder [2] and LayoutCoder [6] both found deterministic planning to be more stable. The proposed planner follows this pattern. It differs from those systems by working on sketch-derived boxes, which are approximate. Sibling alignment and size values are therefore snapped to a coarse grid (for example, a 12-column grid) before layout classes are derived, so that irregular hand-drawn edges do not produce irregular layouts. The trade-off is a loss of fine positional accuracy, which is acceptable for wireframes because they communicate structure rather than pixel positions.

### 3.6 Accessibility-by-Construction Rules

**Input and output.** The input is the layout DOM tree. The output is the same tree with semantic tags, ARIA attributes and contrast-safe colour tokens.

**Mechanism.** A rule table maps IR element types and functional tags to semantic elements: `header`, `nav`, `main` and `footer` landmarks, a single `h1` followed by sequentially nested headings, `button` or `a` for interactive controls, and `label` with `htmlFor` for inputs. Placeholder images receive an `alt` attribute derived from the nearest label, or `alt=""` when decorative. Interactive controls receive accessible names from their labels. Colours come from a fixed palette of Tailwind tokens whose foreground and background pairs have been pre-verified to meet WCAG AA contrast.

**Design rationale.** Oyelayo et al. [3] show that LLM agents are good at semantic violations but poor at layout-dependent and global ones, and that repair seldom leads to full compliance. A11yn [4] shows that models can instead learn to avoid violations at generation time, but this requires a GRPO training run on a dedicated prompt corpus. Because this work already generates code from a typed IR, the global invariants can be enforced as rules, which is cheaper than training and can be checked exactly. Axe-core still runs afterwards as a safety net, since rules cannot cover context-dependent cases, such as whether a label describes its control.

### 3.7 React / TypeScript / Tailwind Emitter

**Input and output.** The input is the accessible DOM tree. The output is a `.tsx` file containing a typed functional component, a `Props` interface where text content is parameterized, and the Tailwind class strings.

**Mechanism.** A template-based emitter walks the tree. Repeated structures (for example, list items or cards with identical sub-trees) are extracted into sub-components and rendered with `.map()` over a typed array. User-visible strings from the IR are placed in a typed default-props object, not hard-coded into JSX. Class strings are sorted in a canonical order. The emitted file is passed through the TypeScript compiler in strict mode and a formatter.

**Design rationale.** Template emission gives the same output for the same IR, which makes the system testable and allows its regressions to be pinpointed. The alternative of an LLM writing React from the DOM would be more flexible but would reintroduce the omission and drift that the IR was designed to avoid. Extracting repeated structures into components improves readability and maintainability, qualities that were assessed for the generated code in the developer study of DECLARUI [5].

### 3.8 Validation Stage: Build, Render and Check

**Input and output.** The input is the generated component. The output is a structured defect report with five parts: compile diagnostics, a list of axe-core violations with severity, a per-element IoU table, CLIP and SSIM scores, and an overall pass/fail decision.

**Mechanism.** The component is placed in a Vite sandbox and compiled with `tsc`. A compile failure ends the iteration with the compiler messages as the defect report, as in the CompileCheck of [5]. On success, Playwright renders the component at desktop and mobile viewports, saves a screenshot and records the bounding rectangle of each element. Three independent checks are then applied.

- *Accessibility.* axe-core (WCAG 2.1 A and AA rule sets) reports violations. They are summarized by a severity-weighted score normalized by DOM size, in the form used in [4], so that a page cannot reduce violations by removing elements.
- *Structure.* IoU between rendered element rectangles and the corresponding IR boxes measures layout drift. DOM similarity against the planner output detects structural change.
- *Visual alignment.* Because a rendered page and a sketch differ in style, the render is converted into a neutral wireframe view (grayscale, outlined boxes, no fills) and compared with the pre-processed sketch using CLIP embeddings from a ViT image encoder, and SSIM on the box layout. This gives an overall alignment signal that is style-invariant.

**Design rationale.** The checks are deliberately independent: IoU against the IR tests the synthesis engine, while CLIP against the sketch tests the perception stage, because an IR that misreads the sketch would still match itself. Comparing against a normalized wireframe view avoids the unreliability of directly comparing a styled render with pencil strokes. Pixel-level comparison alone would be sensitive to fonts and colours. The cost of three checks is small relative to a vision LLM call, since all of them run locally.

### 3.9 Diagnosis, IR-Level Repair and Acceptance Gate

**Input and output.** The input is the defect report and the current IR. The output is either an accepted result or a patched IR that is sent back through synthesis.

**Mechanism.** Defects are mapped to causes. Low IoU for a specific element indicates a perception or planning error for that element. A low CLIP score with high IoU indicates a perception error, such as the wrong element type. Axe-core violations that match known rules (missing `alt`, unlabeled input, insufficient contrast) are repaired by deterministic edits to the IR or the rule table. Remaining defects are passed once to the LLM, together with the sketch, the current IR and the localized defect report, with a request for a minimal JSON patch to the IR. Following the accept/reject design of Oyelayo et al. [3], the patch is accepted only if it (i) passes the Pydantic schema, (ii) strictly reduces the weighted violation score or the layout error, and (iii) does not reduce DOM similarity on unaffected subtrees below a threshold. A rejected patch is discarded and the previous IR is retained.

**Design rationale.** Oyelayo et al. [3] observe that iterations beyond the first yield only a 2% additional fix rate at 1.64 times the API calls, and that unconstrained repair mutates unrelated parts of the DOM. This work therefore limits the LLM to a single patch and operates on the IR, so that the patch can be validated by the same schema and the code is regenerated deterministically. The use of a bounded loop with a best-candidate fallback ensures termination and always yields a usable component. Deterministic fixes come first because they cost no tokens and cannot introduce regressions.

## 4. Literature Adaptation and Contribution Matrix

| Architectural Component | Source (Cited Paper / Proposed Innovation) | Original Form in Literature | Adaptation / Role in Our Architecture |
|---|---|---|---|
| Image compression and resizing | Shaikh [1] | Client-side canvas resize to 800 px and 50% JPEG quality, reducing payloads by 70–85% | Applied with added contrast normalization and stroke-preserving limits so that the OCR channel remains usable |
| Structured JSON output with fence-stripping recovery | Shaikh [1] | Gemini prompted for `{html, css, javascript}` with a tolerant JSON parser | Prompt asks for an element-level IR instead of code; the recovery parser is reused in front of schema validation |
| IR as an explicit, editable layout description | Gui et al. [7]; Jiang et al. [2] | JSON DOM with `type`, `bbox` and `children` from a trained predictor [7]; grounded regions fed to a planner [2] | A closed-vocabulary, Pydantic-validated IR produced by a prompted vision LLM, without a trained structure model |
| Class-wise NMS and spatial fallback | Jiang et al. [2] | Post-processing of MLLM-grounded boxes in the Grounding Agent (Figure 3 of [2]) | Applied to sketch element boxes to remove duplicates and recover missed regions |
| Bounding-box pruning (`min_area`, `max_depth`) | Gui et al. [7] | Pruning of predicted boxes before leaf-level generation | Applied as configurable thresholds to remove stray strokes in hand-drawn sketches |
| Deterministic layout planning | Jiang et al. [2]; Fan et al. [6] | CSS-Grid tree planning [2]; gap-based recursive division and deterministic code fusion [6] | Planner maps IR boxes to Flex/Grid with relative sizing, after snapping boxes to a coarse column grid to tolerate imprecise strokes |
| Div-decoupling constraints | Fan et al. [6] | Relative sizes and non-conflicting margins to avoid layout collapse when fusing snippets | Enforced in the Tailwind class generator so that nested components compose without layout interference |
| Warning against pixel-line cutting and LLM-based assembly | Wan et al. [8] | Recursive division along separation lines; LLM-based assembly (Figure 3 of [8]) | Informs the decision to avoid line-based segmentation on sketches and model-based assembly; local-region prompting is kept as a design principle |
| Functional tagging of components | Zhou et al. [5] | Component-functionality analysis from detection and MLLM analysis | Functional tag per IR element drives semantic tag selection and accessible naming |
| Compile-time validation gate | Zhou et al. [5] | CompileCheck for React Native, up to three rounds | Vite and `tsc` strict-mode compile gate for React/TypeScript, with diagnostics folded into the defect report |
| Multi-layer accept/reject gate for repairs | Oyelayo et al. [3] | Violation reduction, parser validity and DOM-diff check on each LLM patch (Figure 1 of [3]) | Applied to IR patches: schema validity, score reduction, and DOM similarity on unaffected subtrees |
| Cap on LLM repair iterations | Oyelayo et al. [3] | Study of up to three iterations showing diminishing returns and added cost | Hard budget of a single LLM patch, preceded by deterministic fixes |
| DOM-size-normalized, severity-weighted accessibility score | Yoon et al. [4] | Reward for GRPO training, designed to prevent reward hacking by DOM shrinkage | Used as an acceptance metric in the validation stage rather than as a training reward |
| Accessibility invariants applied at generation time | Yoon et al. [4]; Oyelayo et al. [3] | Learned single-pass compliance [4]; analysis of LLM weaknesses on global violations [3] | Rule table for landmarks, heading order, labels and AA-verified colour tokens applied during synthesis |
| Dual-channel text reading (vision LLM and OCR) with explicit uncertainty | Proposed innovation | Not present in the reviewed papers | Handwriting is read by two independent channels, and disagreements are recorded in the IR and reported |
| Wireframe-normalized render for sketch comparison | Proposed innovation | Not present; reviewed systems compare screenshots of styled pages | Render is converted into an outlined wireframe view before CLIP/SSIM comparison with the sketch, making the check style-invariant |
| Dual-reference validation (IR for synthesis, sketch for perception) | Proposed innovation | Not present | IoU against the IR tests the synthesizer; CLIP against the sketch tests the parser; the pairing localizes the fault |
| IR-level repair | Proposed innovation | Reviewed repair loops patch generated code or markup [3, 5] | LLM patches the IR, so that validation reuses the schema and regenerated code remains deterministic |
| Typed, componentized React output | Proposed innovation | Reviewed sketch-capable systems emit untyped HTML/CSS/JS [1, 2] | Strict TypeScript props, extraction of repeated sub-trees and default-prop objects for text content |

## 5. Potential Bottlenecks and Mitigation Strategies

**Perception errors propagating into every later stage.** Because the IR is the sole source for synthesis, an element missed or mistyped by the vision model is reproduced faithfully in the output. Mitigation: the closed vocabulary and schema checks catch malformed output early. Two independent text channels reduce label errors. NMS with spatial fallback addresses duplicates and gaps [2]. The CLIP comparison against the sketch, which is independent of the IR, detects cases where the IR is valid but wrong. The defect report then localizes the problem so that the single LLM patch is targeted.

**Unbounded or regressive correction loops.** Repeated LLM repair is costly and can disturb parts of the page that were already correct [3]. Mitigation: the loop has a fixed budget of one LLM patch, preceded by deterministic fixes. Every patch must pass the schema, reduce the weighted violation or layout error, and keep unaffected subtrees stable. The best candidate is stored, so a rejected patch never makes the result worse, and the loop always terminates with an output.

**Mismatch between visual similarity and structural or accessibility quality.** A styled render can look close to the sketch while being structurally wrong or inaccessible, and an accessibility score can be improved by deleting content [4]. Mitigation: acceptance requires all three checks to pass at once. The accessibility score is normalized by DOM size and weighted by severity [4], IoU checks that every IR element is present at its intended position, and CLIP and SSIM compare against a style-neutral wireframe view of the render. Axe-core covers only part of WCAG, so the final report states which criteria were verified automatically and which need manual review.

**Latency and cost against an interactive budget.** The pipeline contains one or more vision LLM calls, OCR, a Vite compile, headless rendering at two viewports and several checks, and could exceed an interactive latency target. Mitigation: image compression reduces upload and inference time [1]. The vision LLM and OCR run in parallel. Synthesis is rule-based and takes negligible time. The Playwright browser instance and Vite sandbox are kept warm between requests. Schema re-prompts and LLM patches are capped, so the worst case is a known number of model calls (at most one initial call, two schema re-prompts and one repair patch). The provider-agnostic model interface allows a switch to an alternative provider when rate limits are hit. Per-stage timings and token counts are written to the validation report to support tuning.
