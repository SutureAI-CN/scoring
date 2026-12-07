# SutureAI Video Scoring Service (`SutureAI/scoring`)

Asynchronous surgical suturing video analysis & scoring service implementing the **SutureAI Video Scoring API v1** contract (`schemaVersion: 1`), designed with a pluggable engine architecture ready for future VLM phase-montage segmentation and calibrated scoring models.

---

## Architecture

```text
SutureAI Platform ──▶ POST /v1/jobs (multipart video + jobId + taskId)
                  ◀── 202 Accepted { jobId, status, createdAt }
                  ──▶ GET  /v1/jobs/{jobId} (poll progress / stage / result)
                  ──▶ DELETE /v1/jobs/{jobId} (cancel + immediate video deletion)
```

### Repository Layout

```text
.
├── src/suture_scoring/
│   ├── config.py           # Environment-driven Settings (.env optional)
│   ├── schemas.py          # Strict Pydantic v2 models (schemaVersion: 1)
│   ├── store.py            # Thread-safe SQLite (WAL) job store & recovery
│   ├── media.py            # Safe UUID upload storage, FFprobe & FFmpeg extraction
│   ├── worker.py           # ThreadPoolExecutor job runner & cancellation/cleanup
│   ├── main.py             # FastAPI app factory & standardized error handlers
│   ├── api/
│   │   ├── v1.py           # /v1/health, /v1/capabilities, /v1/jobs*
│   │   └── debug.py        # Optional local debug UI (SCORING_ENABLE_DEBUG_UI=true)
│   └── engines/
│       ├── base.py         # ScoringEngine ABC, ScoringError, PhaseSegment
│       ├── vlm_events.py   # Windowed VLM event extraction engine (default)
│       └── registry.py     # Pluggable engine registry
├── prompts/
│   └── vlm_events_zh.txt   # Decoupled VLM prompt template
├── docs/
│   └── model-principles.md # Technical design & architecture notes
├── static/
│   └── index.html          # Local debug viewer (not mounted unless enabled)
├── tests/                  # Unit & API tests (mocked media & VLM, zero API cost)
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

---

## Quickstart

### Prerequisites

- Python **3.11+**
- `ffmpeg` and `ffprobe` available on `PATH` (or configured via `SCORING_FFMPEG_PATH` / `SCORING_FFPROBE_PATH`)

### Local Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
cp .env.example .env
```

Fill in `VLM_API_BASE_URL`, `VLM_API_KEY`, and `VLM_MODEL` in `.env`, then start the service:

```bash
uvicorn suture_scoring.main:app_factory --factory --host 0.0.0.0 --port 9000
```

- OpenAPI docs: `http://127.0.0.1:9000/docs`
- Health check: `http://127.0.0.1:9000/v1/health`
- Local debug UI (only when `SCORING_ENABLE_DEBUG_UI=true`): `http://127.0.0.1:9000/debug`

---

## Configuration

All settings are environment-driven (with optional `.env` file support). See [`.env.example`](.env.example) for defaults.

| Variable | Default | Description |
|---|---|---|
| `SCORING_API_KEY` | *(unset)* | Optional Bearer token for `/v1/capabilities` and `/v1/jobs*`. Disabled if unset for local dev. |
| `SCORING_DATA_DIR` | `./data` | Persistent storage for `jobs.db`, uploaded videos, and temp frames. |
| `SCORING_FFMPEG_PATH` / `SCORING_FFPROBE_PATH` | *auto-discover* | Optional explicit paths to FFmpeg/FFprobe; defaults to `shutil.which`. |
| `SCORING_MAX_VIDEO_BYTES` | `1073741824` | Maximum upload size (1 GiB). |
| `SCORING_MAX_DURATION_SECONDS` | `1200` | Maximum video duration (20 minutes). |
| `SCORING_ENGINE` | `vlm_events` | Active engine key registered in `EngineRegistry`. |
| `SCORING_MAX_CONCURRENT_JOBS` | `2` | Worker pool concurrency; excess jobs wait in queue. |
| `SCORING_ENABLE_DEBUG_UI` | `false` | Mounts `/debug`, `/uploads`, and legacy `/api/v1/*` adapter when `true`. |
| `SCORING_SAMPLE_DIR` | *(unset)* | Optional sample video directory for `/api/v1/load-sample` (debug UI only). |
| `VLM_API_BASE_URL` | `""` | OpenAI-compatible multimodal base URL (e.g., `https://api.openai.com/v1`). |
| `VLM_API_KEY` | `""` | API key for the upstream VLM provider. |
| `VLM_MODEL` | `""` | Multimodal model identifier. |
| `VLM_TIMEOUT_SECONDS` | `45.0` | Per-window HTTP timeout. |
| `VLM_MAX_RETRIES` | `2` | Retry count on transient upstream errors (429/5xx/timeouts). |
| `VLM_EXTRACTION_FPS` | `1.0` | Frame extraction FPS passed directly to FFmpeg. |
| `VLM_WINDOW_SECONDS` | `10.0` | Sliding window duration in seconds. |
| `VLM_FRAMES_PER_WINDOW` | `10` | Max frames sent per VLM window request. |

---

## API v1 Contract Summary

All HTTP errors use the standardized envelope:

```json
{ "error": { "code": "unsupported_task", "message": "...", "retryable": false } }
```

| Endpoint | Auth | Behavior |
|---|---|---|
| `GET /v1/health` | Public | Returns service health, active engine/model, `modelLoaded`, `queueLength`, `runningJobs`, and FFmpeg/FFprobe availability. |
| `GET /v1/capabilities` | Bearer (if set) | Returns `schemaVersions: [1]`, model metadata, supported `taskId`s and their applicable dimensions, and size/duration limits. |
| `POST /v1/jobs` | Bearer (if set) | Accepts multipart `video`, `jobId`, `taskId` (optional `durationSeconds`, `sha256`, `options`). Idempotent on `jobId`. Validates `jobId` (`400`), `taskId` (`422`), extension (`415`), size (`413`), queue capacity (`429`). Returns `202 Accepted`. |
| `GET /v1/jobs/{jobId}` | Bearer (if set) | Fast SQLite lookup returning `status`, monotonic `progress` (`0..1`), ordered `stage`, `stageMessage`, and `result` (`schemaVersion: 1`) or `error`. |
| `DELETE /v1/jobs/{jobId}` | Bearer (if set) | Cancels queued/running jobs and immediately deletes uploaded video and temporary frames from disk. |

### Supported Tasks & Dimension Weights (`vlm_events` v0)

| `taskId` | Applicable Dimensions |
|---|---|
| `simple-suturing` | `efficiency`, `accuracy`, `procedural_flow`, `safety`, `product_quality` |
| `knot-tying` | `accuracy`, `procedural_flow`, `safety`, `product_quality` |
| `needle-handling` | `efficiency`, `accuracy`, `safety` |

`overallScore` is computed as the normalized weighted average of applicable dimension scores using weights: `efficiency` `0.15`, `accuracy` `0.25`, `procedural_flow` `0.25`, `safety` `0.20`, `product_quality` `0.15`. Every `vlm_events` result includes a disclosure note in `notes` indicating that scores are preliminary v0 event-derived heuristics until a calibrated scoring model is integrated.

---

## Plugging In New Engines

To integrate a new engine (such as a 4×4 montage VLM phase-segmentation engine or a trained kinematic/OSATS scorer):

1. Subclass `ScoringEngine` from `src/suture_scoring/engines/base.py` and implement `analyze(ctx: AnalysisContext) -> ScoringResultV1` (reusing `PhaseSegment` if needed for phase-interval outputs).
2. Register the engine in `src/suture_scoring/engines/registry.py`:
   ```python
   registry.register("vlm_phase_montage", VlmPhaseMontageEngine)
   ```
3. Select it via `SCORING_ENGINE=vlm_phase_montage`.

---

## Running Tests

Tests run completely offline with mocked FFmpeg/FFprobe and mocked VLM HTTP clients:

```bash
pytest -v
```
