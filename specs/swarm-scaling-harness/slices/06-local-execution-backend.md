# Slice 6 — Optional Local Execution Backend (`--backend local`)

## 1. Contract Unlocked

Adds a **zero-Modal-cost local execution backend** (`--backend local`) alongside the existing Modal cloud backend (`--backend modal`, untouched), so Sawyer can run the exact same `cuad-opt` experiment locally on a Docker + NVIDIA GPU workstation (Ryzen 9 5900X + 32 GB RAM + RTX 3080 10 GB) and pay **only** for external APIs (OpenRouter `inkling-2-mini` + TypeSafe `Jev`).

Preserves 100% parity with the cloud experiment contract:
- **Zero edits to `services/modal_app.py`, `services/world.py`, `infra/msgboard_app.py`, or `legion/`** — cloud deployment keeps working identically and Modal container images never rebuild.
- **Exact `/vol/data` and `/vol/artifacts` mount parity** inside Docker workers so agent training scripts referencing `/vol/data/train_texts.jsonl` or `CUAD_DATA_DIR` work identically on local and Modal.
- **Same 7-file v1 run artifact contract** (`run_meta.json` with `"backend": "local"`, `legion_run.json`, `legion_events.jsonl`, `events.jsonl`, `export.json`, `pipeline.bundle`, `test_trajectory.json`) so Slices 2–5 (`eval_test.py`, `timeline.py`, `diagnostics.py`, `analyze_scaling.py`) consume local and cloud runs seamlessly without special cases.
- **Serialized GPU access (`threading.Lock`)** on the single local GPU (RTX 3080 10 GB VRAM) so concurrent $N=4, 8$ training/Docling/inference calls queue cleanly instead of OOMing.

---

## 2. API Seam & Module Ownership

### New Local Execution Package: `cuad-opt/local_backend/`
Kept strictly outside `cuad-opt/services/` so Modal images never pick up local Docker runtime code.

- **`cuad-opt/local_backend/__init__.py`**
- **`cuad-opt/local_backend/world_server.py`** *(sole owner of local `CuadOptWorld` ASGI host + Docker eval/GPU workers)*:
  - `LocalWorldService`: duck-types the exact service interface expected by `services.modal_app.build_world_asgi` (`world_token`, `admin_token`, `openrouter_key`, `typesafe_key`, `_model_pricing`, `local_root`, `vol_root`, `data_root`, `artifacts_root`, `_run_id`, `_budget_cap_usd`, `_mode`, `_min_delta_f1`, `_msgboard_cfg`, `_world`, `_inner`, `_rwlock`, `_make_world`, `_build_world_asgi`, `_persist_to_vol`, `_write_active_meta`).
  - **Scheme middleware:** Wraps `build_world_asgi(local_service, docling_fn=..., infer_fn=...)` in a 6-line ASGI wrapper that injects `x-forwarded-proto: http` when absent (avoiding `modal_app.py:1054` defaulting plain HTTP requests to `https://`).
  - **Persistent local Docker worker containers** (mounted with `<data_dir>:/vol/data:ro` and `<artifacts_dir>:/vol/artifacts:rw`, plus `--add-host=host.docker.internal:host-gateway`):
    - **CPU eval worker (`cuad-local-eval` image):** mirrors Modal `_base_eval_image` (`pymupdf`, `pdfplumber`, `pypdf`, `rank-bm25`, `scikit-learn`, `lightgbm`, `numpy`, `scipy`, `pydantic`, `pydantic-ai`, `openai`, `httpx`, `rapidfuzz`, `joblib`). `eval_runner` fans out PDFs across a bounded `ThreadPoolExecutor(max_workers=eval_workers)` (default `6`) executing inside the warm eval container via `docker exec` (sub-second per PDF, zero host Windows Python pollution, safe isolation of LLM-generated `extract()` code). Callbacks to World (`ctx.jev_query`, `ctx.parse_pdf_docling`, `ctx.infer_artifact`) hit `http://host.docker.internal:<world_port>`.
    - **GPU ML/Docling worker (`cuad-local-gpu` image, started with `--gpus all` unless `--no-gpu`):** mirrors Modal `_base_gpu_ml_image` + `docling`. `train_runner` (`use_gpu=True`), `infer_fn`, and `docling_fn` execute inside the warm GPU container behind a single **`threading.Lock`** (preventing 10 GB VRAM OOMs under $N=4, 8$). CPU training jobs (`use_gpu=False`) run in the CPU worker container without blocking the GPU lock.
    - **GPU cost metering:** Local GPU seconds are logged in `spend_ledger` with `kind="gpu_train" | "gpu_infer" | "gpu_docling"` and `cost_usd = 0.0` (so `world_usd` reflects actual out-of-pocket cloud API spend — i.e., TypeSafe `Jev` — while `gpu_seconds` is still tracked for diagnostics!).
- **`cuad-opt/local_backend/msgboard_server.py`** *(sole owner of local Msgboard ASGI host)*:
  - `LocalMsgboardService`: runs `msgboard.server.Board` + `create_app` wrapped by `infra.msgboard_app.build_msgboard_asgi` (supporting `/_admin/reset` identically to Modal `swarm-msgboard`), storing SQLite state under `cuad-opt/local_state/msgboard/` on `0.0.0.0:8782`.
- **`cuad-opt/local_backend/docker/Dockerfile.eval` & `Dockerfile.gpu`:**
  - Clean `python:3.12-slim` Dockerfiles matching Modal's exact package lists (built once locally by `scripts/local_stack.py --build`).

### Local Spec Files & CLI Integration
- **`cuad-opt/spec-no-llm-local.yaml` & `cuad-opt/spec-acc-n1-local.yaml`:**
  - Identical to `spec-no-llm.yaml` / `spec-acc-n1.yaml` EXCEPT:
    ```yaml
    environment:
      backend: docker
    ```
    (omits `app_name`, which `legion/harbor/config.py:156` forbids outside `backend: modal`).
  - Keep `transport: http` on `world` and `message_board` resources (required for Windows Docker Desktop where host `AF_UNIX` sockets do not cross into the WSL2 VM) pointing to `${CUAD_WORLD_URL}` and `${MSGBOARD_URL}` (`http://host.docker.internal:8781` and `http://host.docker.internal:8782` inside containers).
- **`cuad-opt/scripts/local_stack.py`** *(thin CLI to manage the local stack)*:
  - `uv run python scripts/local_stack.py --build` — builds `cuad-local-eval` and `cuad-local-gpu` Docker images once (and verifies `cuad-opt/data/` exists, printing the exact `scripts/prepare_cuad.py` + `scripts/prepare_train_texts.py` commands if missing).
  - `uv run python scripts/local_stack.py up [--world-port 8781] [--msgboard-port 8782] [--eval-workers 6] [--no-gpu]` — checks Docker daemon liveness, starts warm eval + GPU worker containers, serves Local World (`0.0.0.0:8781`) and Local Msgboard (`0.0.0.0:8782`), prints local tokens/URLs, and cleans up worker containers on `SIGINT`/`SIGTERM`.
  - `uv run python scripts/local_stack.py status` — checks Docker daemon, image presence, local data splits, GPU availability (`docker run --rm --gpus all`), and `/manifest` / `/v1/health` reachability.
- **Updates to `cuad-opt/scaling/launch.py` & `cuad-opt/scripts/run.py`:**
  - Add `--backend modal|local` (default `modal` to preserve existing cloud default; `run_meta.json["backend"]` records `"modal"` or `"local"`).
  - When `--backend local`:
    - `resolve_spec_and_task(...)` selects `spec-acc-n1-local.yaml` (`N=1`) or `spec-no-llm-local.yaml` (`N>=2`).
    - Host-side `run.py` / `archive_run.py` / `eval_test.py` calls hit `http://127.0.0.1:<world_port>` / `http://127.0.0.1:<msgboard_port>`, while `legion_env` passes `CUAD_WORLD_URL=http://host.docker.internal:<world_port>` and `MSGBOARD_URL=http://host.docker.internal:<msgboard_port>` so Docker agent containers reach the host services seamlessly.
    - `validate_launch_limits(...)` skips the Modal 24h sandbox check when `backend == "local"` (still enforces `run_timeout_s > loop_until`, `budget_usd > 0`, `agent_max_turns >= 1`).
    - When `agents >= 6` on `--backend local`, prints a clear warning if `task.toml` `memory_mb * agents` exceeds host RAM (recommending `memory_mb = 2048` for `N=8` on 32 GB machines).

---

## 3. Human-Runnable Surface

```bash
cd cuad-opt
# 1. One-time dataset prep (if cuad-opt/data/ isn't populated locally yet):
uv run python scripts/prepare_cuad.py
uv run python scripts/prepare_train_texts.py

# 2. One-time local worker image build & readiness check:
uv run python scripts/local_stack.py --build
uv run python scripts/local_stack.py status

# 3. Start local World + Msgboard in terminal 1:
uv run python scripts/local_stack.py up

# 4. Run a local sweep in terminal 2 (pays ONLY OpenRouter + TypeSafe Jev):
uv run python scripts/run.py --backend local --agents 1 --seed 1 --agent-budget 2.0 --manifest scaling_manifest.json
uv run python scripts/eval_test.py --run-id <run_id>
```

And cloud runs remain unchanged:
```bash
uv run python scripts/run.py --backend modal --agents 4 --seed 1 --agent-budget 2.0 --manifest scaling_manifest.json
```

---

## 4. Verification Gates

Create `cuad-opt/tests/test_local_backend.py`:
1. **Real Legion Docker spec validation:** Load `spec-acc-n1-local.yaml` and `spec-no-llm-local.yaml` through `legion.harbor.spec.Spec.load()` — verify `environment.backend == "docker"`, `app_name is None`, `Spec.checks()` passes, and `spec-acc-n1-local.yaml` omits `message_board`.
2. **Local World ASGI contract test (no Docker required):** Spin up `LocalWorldService` + wrapped `build_world_asgi` with mocked `eval_runner`/`train_runner`/`docling_fn`/`infer_fn` using `httpx.ASGITransport` -> verify:
   - Plain HTTP requests set `world._public_base_url` with `http://` (NOT `https://`!).
   - `POST /_admin/reset`, `GET /_admin/state`, `POST /_admin/eval_split`, `GET /_admin/export`, and `POST /proxy/typesafe/v1/systemone` behave identically to Modal `WorldService`.
   - Local GPU calls record `gpu_seconds > 0` with `cost_usd == 0.0` (only TypeSafe `Jev` increments `world_usd`).
3. **GPU serialization lock test:** Dispatch two concurrent GPU jobs to `LocalWorldService` with mocked runner -> assert execution intervals are strictly non-overlapping (proving the GPU lock prevents 10 GB VRAM OOMs).
4. **Local Msgboard ASGI test:** Verify `LocalMsgboardService` boots cleanly with `build_msgboard_asgi`, handles `POST /_admin/reset`, channel creation, and message posting.
5. **Launcher `--backend local` routing test:** Verify `scripts/run.py --backend local --agents 4 --dry-run` selects `spec-no-llm-local.yaml`, maps container env URLs to `host.docker.internal`, keeps host admin calls on `127.0.0.1`, and records `"backend": "local"` in `RunMeta`.
6. **Zero `services/` drift guard:** Confirm `services/modal_app.py` and `services/world.py` require zero edits (cloud tests `tests/test_modal_app.py`, `tests/test_world.py`, `tests/test_msgboard_app.py` remain untouched and green).

Commands:
```bash
cd cuad-opt
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v tests/test_local_backend.py tests/test_scaling_launch.py
```

---

## 5. Delegated Decisions & Must-Stay-Green

- **Delegated to implementer:** Exact `docker exec` framing (stdin/stdout JSON vs temp workdir under `/vol/artifacts/_tmp`), port defaults (`8781`/`8782`), and container cleanup helpers in `local_backend/`.
- **Must stay green:** All Slices 1–5 tests, `tests/test_modal_app.py`, `tests/test_world.py`, `tests/test_msgboard_app.py`, `ruff check ..`, and full Modal cloud execution via `--backend modal`.
- **Experimental note:** `scaling_report.md` (Slice 5) surfaces each run's `backend` (`local` vs `modal`) in the Run Integrity Audit table and warns if a single sweep mixes `local` and `modal` runs (so wall-clock speedup comparisons are never unknowingly confounded by local single-GPU queueing).
- **Human feedback that would change this slice:** Preferring host-native Python execution (no Docker) for CPU evals instead of containerized `cuad-local-eval`, or adding an optional `--local-ollama-url` flag for `N=1` local-LLM dry runs.
