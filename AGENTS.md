# `SutureAI-CN/scoring` — L2 Repo Manifest

> **Parent Standards**: Always read **L0** [`SutureAI-CN/.github/AGENTS.md`](https://github.com/SutureAI-CN/.github/blob/main/AGENTS.md) first; load L1 docs (`git-and-pr-workflow.md`, `architecture-and-registries.md`, `dual-env-and-docker.md`) only when relevant.
> **How to Extend**: Read [`docs/extension-playbook.md`](./docs/extension-playbook.md) before adding a `ScoringEngine`, prompt template, task capability, or evaluation metric.
> **Team Focus & Human Newcomers**: Human newcomers focus on project walkthroughs, literature/product research, black-box testing/verification, and filing reproducible Issues + concise briefings per [`SutureAI-CN/.github/CONTRIBUTING.md`](https://github.com/SutureAI-CN/.github/blob/main/CONTRIBUTING.md) (no core coding required). Core code changes in this repository are executed by the Lead Maintainer + AI Agents consuming those verified Issues.

## Repo Boundaries & Runtime Contract

- **Internal Network Only**: Default port `9000` MUST bind strictly to localhost (`127.0.0.1:${SCORING_HOST_PORT:-9000}:9000`) — never expose publicly.
- **Strict v1 Wire Contract**: Preserve `/v1/health`, `/v1/capabilities`, `/v1/jobs*`, and `ScoringResultV1` (`src/suture_scoring/schemas.py`, `extra="forbid"`).
- **Honest Failure Rule**: NEVER fabricate silent fallback events, synthetic timelines, or fake scores when upstream VLM calls fail or time out; surface explicit `ScoringError` states.
- **Decoupled Prompts & Data**: Store VLM prompts under `prompts/` (mounted read-only `./prompts:/app/prompts:ro`); store SQLite `jobs.db`, uploads, and temp frames in `/app/data` (`SCORING_DATA_DIR=/app/data`). Keep `SCORING_ENABLE_DEBUG_UI=false` by default.
- **100% Offline Tests**: Unit tests and CI MUST NEVER make real paid VLM API calls.
- **No Local PR Template**: Intentionally inherits `SutureAI-CN/.github/PULL_REQUEST_TEMPLATE.md`.

## Verification Commands

- **Pre-PR Ecosystem Gate (WSL / Linux)**:
  ```bash
  python3 ../.github/tools/eco_doctor.py check --repo . --base-ref origin/main --markdown
  ```
- **Offline Tests**:
  - Windows PowerShell: `.\.venv\Scripts\python.exe -m pytest -v`
  - WSL (using Windows venv without clobbering `.venv`):
    ```bash
    ./.venv/Scripts/python.exe -m pytest --basetemp='F:\ws-dev\systems\ar-suture-ai\.tmp\pytest-scoring' < /dev/null
    ```
- **Docker Config Check**: `docker compose config -q` (from WSL: `cmd.exe /c "docker compose config -q" < /dev/null`)
