# Decisions Log

| Date | Phase | Topic / Question | Decision |
|---|---|---|---|
| 2026-12-02 | P0 | Node.js setup | Scaffold `src/web/package.json` in P0; defer installing local Node.js runtime (`src/.tools/node/`) and `node_modules` until P4. |
| 2026-12-02 | P0 | Python packages & caches | Install `pydantic`, `httpx`, `pillow`, `pytest`, `pyyaml` into `src/.venv` with pinned versions in `src/requirements.txt`; redirect caches to `src/.cache/` (`pip`, `npm`, `hf`, `playwright`, `easyocr`). |
| 2026-12-02 | P0 | API keys & smoke tests | Read keys solely from environment variables `GEMINI_API_KEY` (Google Gemini API) and `OPENROUTER_API_KEY` (OpenRouter). User runs `smoke_live.py` manually in their own terminal. |
| 2026-12-02 | P0 | Open Q#13 — Model chain & direction (F-111) | Keep both `gemini-3.8-flash` and `gemini-3.6-flash`. OpenRouter order: `google/gemma-4-31b-it:free` then `nvidia/nemotron-3.5-super-vl:free`. Default chain (`strong_to_weak`): `gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.6-flash` → `gemini-3.5-flash-lite` → `google/gemma-4-31b-it:free` → `nvidia/nemotron-3.5-super-vl:free`. |
| 2026-12-02 | P0 | Open Q#14 — Cooldowns (F-112) | Defaults: `60s` on HTTP 429, `30s` on 5xx / timeout, disable for run on HTTP 404 (all configurable via `CooldownConfig`). |
| 2026-12-02 | P0 | Open Q#15 — Reasoning / thinking levels (F-114) | Default to `low` for Gemini thinking models (`gemini-4-hydrogen`, `gemini-3.8-flash`) and `off` for `nvidia/nemotron-3.5-super-vl:free` to save latency and tokens; configurable per model and per request. |
| 2026-12-02 | P0 | Human review log path | Store visual checkpoint log at `src/reviews/review_log.md` so all created files stay strictly inside `src/`. |
| 2026-12-02 | P0 | Communication format | User requested concise bullet points only in responses without repeating known specifications. |
| 2026-12-03 | P0 | API keys via gitignored `.env` (authorized `docs/ROADMAP.md` edit) | Load API keys automatically from gitignored `src/.env` when present, with existing environment variables always taking precedence. Added `src/.env.example`, empty `src/.env`, and `src/.gitignore` ignoring `.env`. AI must never read, print, or log `.env`. Updated Invariant #9 and `F-110` in `docs/ROADMAP.md` with explicit user permission. |
| 2026-12-03 | P0 | Git repository initialization | Initialized git at project root (`/home/mustafa/Downloads/wireframe_to_code`) tracking `docs/`, `data/`, and `src/` (with `src/.env`, `src/.venv/`, `src/.cache/` ignored via `src/.gitignore`) to support `F-122` and `F-133`. |
