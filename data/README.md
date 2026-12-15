# Ground-truth IR drafts (12 sketches)

Status: DRAFT. Boxes were estimated by eye and checked on overlays; not pixel-exact.
Review each `overlays/Sxx_overlay.jpg` and fix anything that is clearly off.

## Conventions used (change them if your final schema differs)
- Coordinates: `bbox = [x, y, w, h]`, normalized 0..1 relative to the root box (the drawn area, i.e. the outer frame).
- Root element: type `page` (placeholder; rename to the root type of your Pydantic schema). S18 has no drawn frame, so its root is synthetic (`root_synthetic: true`).
- `text` = wavy-line text block (no label) OR a short handwritten text with its written words as label (logo, list rows, footer text, stat values).
- `heading` = page/section/card titles. `label` = captions of inputs, stat cards, and small standalone captions.
- `nav` = the whole link group as ONE element; the label lists the links in order.
- Consecutive wavy lines are merged into one `text` block.
- `list` rows are `text` children labeled with the written word (the wavy line is part of the row).
- Labels keep the author's spelling, including typos (S03: "Freash beans", "Coffe House").
- Textarea (S07) is typed `input`.
