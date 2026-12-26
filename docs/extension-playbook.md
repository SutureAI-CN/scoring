# `SutureAI-CN/scoring` — L2 Extension Playbook

> **When to load**: Only when adding a new scoring engine, VLM prompt template, task capability, or offline evaluation regression check in `scoring`.
> Follow the **Unified Registry Standard** in `SutureAI-CN/.github/docs/agents/architecture-and-registries.md`.

---

## 1. Adding a New `ScoringEngine`

1. Implement a subclass of `ScoringEngine` (`src/suture_scoring/engines/base.py`) in `src/suture_scoring/engines/<engine_name>.py`.
   - Define `name`, `version`, `supported_tasks`, `is_ready(settings)`, and `analyze(ctx) -> ScoringResultV1`.
   - Check `ctx.is_cancelled()` cooperatively and report monotonic progress via `ctx.report_progress(progress, stage, message)`.
   - Raise structured `ScoringError` on upstream/media failures — never synthesize fake events or scores.
2. If the engine uses external LLM/VLM prompts, register the template file in `src/suture_scoring/prompts.py` (`default_prompt_registry.register(...)`) with `required_placeholders` and place the file under `prompts/<file>.txt`.
3. Register the engine in `src/suture_scoring/engines/registry.py` (`build_default_registry()`) with `description` and `prompt_keys=(...)`. Never add `if/elif` engine branching in `main.py` or `worker.py`.
4. Add offline tests in `tests/` confirming `default_registry.validate(prompts_dir=...)` returns `[]` and engine failures behave honestly.

---

## 2. Adding a New Prompt Template

1. Add the plain-text template under `prompts/<name>.txt` using `$placeholder` syntax (`string.Template`).
2. Register its `PromptSpec` in `src/suture_scoring/prompts.py` including every required `$placeholder` so `PromptRegistry.validate()` catches accidental template drift before runtime.
3. Never inline multi-paragraph prompt strings directly in Python engine code.

---

## 3. Running Offline Phase-Segmentation Evaluation

Use the offline evaluator CLI (`src/suture_scoring/evaluation/`) with mocked/recorded JSON predictions (zero paid VLM calls):
```bash
python -m suture_scoring.evaluation --help
```

---

## 4. Evolving `ScoringResultV1`

1. Update `code/.github/contracts/scoring-result.v1.golden.json` first.
2. Update `src/suture_scoring/schemas.py` (`ScoringResultV1`, `DimensionKey`, `StageName`) keeping `extra="forbid"`.
3. Add regression tests in `tests/test_registry_and_contracts.py` and run `python3 ../.github/tools/eco_doctor.py check --umbrella ..` to verify parity with `platform`.
