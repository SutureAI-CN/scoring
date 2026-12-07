# Repository Agent Guidelines (`SutureAI-CN/scoring`)

This repository inherits all organization-wide engineering, PR, and safety standards from:
- **Org Standard**: https://github.com/SutureAI-CN/.github/blob/main/AGENTS.md

In case of conflict, the stricter rule applies.

## Hard Rules

### 1. Mandatory Chinese PR & Approval Header
- Every pull request description and human-approval message **MUST** begin with a handwritten plain-Chinese summary section titled `## 变更摘要（中文）` explaining:
  1. What changed
  2. Why it changed
  3. Affected scope
  4. Verification commands and results
- Do not add a local `.github/pull_request_template.md`; this repository inherits `SutureAI-CN/.github/PULL_REQUEST_TEMPLATE.md` automatically.

### 2. Strict Docs-vs-Code Separation
- Documentation edits (`docs/**`, `README.md`, `*.md`) **MUST** live on standalone `docs/<topic>` branches and PRs.
- **NEVER** mix documentation/markdown changes with application code, container, or CI changes in the same branch, commit, or PR.

### 3. API Contract, Decoupling & Honest Failure
- Strictly preserve the `/v1/health`, `/v1/capabilities`, and `/v1/jobs*` API contract and `schemaVersion: 1` payload schema (`src/suture_scoring/schemas.py`).
- Keep VLM prompt templates decoupled under `prompts/` (never inline long prompt strings into engine code).
- Register any new inference, phase-segmentation, or calibrated scoring engines via `src/suture_scoring/engines/base.py` (`ScoringEngine`) and `src/suture_scoring/engines/registry.py`.
- **NEVER** fabricate silent fallback events, synthetic timelines, or fake scores when the upstream VLM fails or times out; surface explicit error states instead.
- **NEVER** make real paid VLM API calls in unit tests or CI. All tests must remain 100% offline with mocked media/HTTP clients.

### 4. Docker-First & Network Security
- Default service port is `9000` and **MUST** bind to `127.0.0.1` on the host (`127.0.0.1:${SCORING_HOST_PORT:-9000}:9000`) — internal-only, never exposed directly to the public internet.
- Persistent SQLite job state (`jobs.db`), uploaded videos, and temp frames **MUST** live in the mounted data volume at `/app/data` (`SCORING_DATA_DIR=/app/data`).
- Mount prompt templates read-only (`./prompts:/app/prompts:ro`).
- Keep `SCORING_ENABLE_DEBUG_UI=false` by default in container and production environments.
- Never commit `.env`, secrets, runtime videos, SQLite databases, or `.tmp/` artifacts.

## Common Commands

```powershell
# Run the containerized service locally (binds 127.0.0.1:9000)
docker compose up --build

# Validate compose configuration (works without .env present)
docker compose config -q

# Run offline test suite (Windows venv)
.\.venv\Scripts\pytest.exe -v

# Run offline test suite (activated venv / Linux / CI)
pytest -v
```
