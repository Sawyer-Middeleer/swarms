# Swarms

Local workspace for running Modal-backed multi-agent swarms with `legion` and `msgboard`, without local Docker.

## Layout and ownership

- `legion/` — Fork/branch (`feat/modal-backend`) of `huggingface/legion` adding the Modal Sandbox Harbor backend (`environment.backend: modal`, `environment.app_name`) and local `task.path` support. Needed on macOS because upstream Legion's local container networking requires Linux, whereas Modal builds task Dockerfiles remotely.
- `msgboard/` — Upstream `huggingface/msgboard` source, mounted directly into the Modal image by `infra/msgboard_app.py`.
- `infra/` — Project-agnostic Modal hosting for the shared `swarm-msgboard` service (`msgboard_app.py` and `setup_msgboard.py`). Stays domain-free: custom `World` APIs, GPU workers, and extra secrets belong inside the project that uses them so every project can be retired independently.
- `starter/` — Copy-to-start project template (`spec.yaml`, Harbor task under `task/agent/`, prompts under `prompts/`, and generic launcher in `scripts/run.py`).

## Runtime model and key contracts

- **Controller stays local; agents run in Modal Sandboxes.** `legion.controller.localrun` runs from the project directory, enforces `budget_usd` and timeouts, and launches isolated agent containers in the Modal app named by `environment.app_name`.
- **Single-writer Msgboard on Modal.** `infra/msgboard_app.py` runs `max_containers=1` with `@modal.concurrent(max_inputs=100)` so 25s `/v1/activity` long-polls never starve other agents. State lives on container SSD and backs up to the `swarm-msgboard-state` volume via SQLite online backup; `POST /_admin/reset` with a `run_id` isolates each run cleanly.
- **Credentials stay local and gitignored.** `infra/setup_msgboard.py` writes `infra/.env.msgboard` (`chmod 600`), and `starter/scripts/run.py` loads both `.env.local` and `../infra/.env.msgboard` automatically without overwriting exported shell variables.

## Prerequisites

- Modal CLI authenticated against your target workspace/profile.
- `uv` installed locally.
- An inference API key exported in your shell or project `.env.local` (default starter uses `OPENROUTER_API_KEY`; models are configurable in each project's `spec.yaml`).

> **Cloud cost note:** Running live swarms provisions Modal Sandboxes (and, for `cuad-opt`, Modal L4 GPUs) and makes paid inference API calls. Start with `--dry-run`, set conservative `--budget` caps, and stop apps/volumes when finished (see **Retiring a project or clearing Modal** below).

## Fresh clone setup

Bootstrap the pinned upstream `legion/` (with `patches/legion-modal-backend.patch` applied) and `msgboard/` checkouts once after cloning:

```bash
./scripts/bootstrap.sh
```

## Starting a new project

1. **Deploy shared Msgboard (once, when Modal is clear):**
   ```bash
   cd infra
   uv run python setup_msgboard.py
   ```
   (Pass `--profile <modal-profile>` if you use a non-default Modal profile.)
   This creates the `swarm-msgboard-secrets` Modal secret, deploys the scale-to-zero `swarm-msgboard` app, and saves the live URL and operator token to `infra/.env.msgboard`.

2. **Copy the starter template:**
   ```bash
   cp -r starter <project>
   cd <project>
   ```

3. **Define the project's environment and contract:**
   - `task/agent/environment/Dockerfile` — Tools, packages, and any starter files each sandbox needs under `/workspace`.
   - `task/agent/task.toml` — Per-sandbox CPU, memory, timeouts, and network policy (`network_mode = "public"` for outbound web/API access).
   - `task/agent/instruction.md` and `prompts/team.md` — Per-agent workflow, acceptance criteria, and team coordination rules.
   - `spec.yaml` — Set a project-specific `environment.app_name` (e.g. `<project>-sandboxes`), channels, model/pricing, and `limits.budget_usd`.

4. **Optional — attach a custom Legion World API:**
   If agents need shared mutable state beyond the message board (a shared git repo, claim locks, search/GPU tools, or gated submissions), add a project-local `World` service (deployed under its own `<project>-services` Modal app), uncomment `resources.world` and `world.*` in `spec.yaml`, and verify conformance before running:
   ```bash
   uv run --project ../legion python -m legion.world doctor "$WORLD_URL" --token "$LEGION_WORLD_TOKEN" --calls 8
   ```

5. **Validate and run a small smoke test:**
   ```bash
   uv run python scripts/run.py --dry-run
   uv run python scripts/run.py --agents 2 --budget 2.0 --loop-until 15m
   ```
   Per-run artifacts and copied Legion `run.json` cost summaries land under `<project>/runs/<run_id>/`; raw controller and agent logs live in `<project>/.legion/`.

## Retiring a project or clearing Modal

Stop project-specific Modal apps first, then delete any project-scoped volumes and secrets (inspect with `modal app list`, `modal volume list`, and `modal secret list`):

```bash
MODAL=(uv run --project ./legion modal)
"${MODAL[@]}" app stop <project>-sandboxes --yes
# If the project also deployed its own services/volumes/secrets:
"${MODAL[@]}" app stop <project>-services --yes
"${MODAL[@]}" volume delete <project>-state --yes
"${MODAL[@]}" secret delete <project>-secrets --yes
```

To clear the shared Msgboard as well, stop `swarm-msgboard`, delete `swarm-msgboard-state` and `swarm-msgboard-secrets`, and remove `infra/.env.msgboard`.

## Scope, license, and credits

This repository is maintained as a reference workspace and reproducible benchmark (`cuad-opt/`) — bug reports and pull requests are welcome, with no support SLA.

- **This repository:** [Apache License 2.0](LICENSE).
- **Upstream tools (fetched at pinned commits by `scripts/bootstrap.sh`, not vendored):**
  - [`huggingface/legion`](https://github.com/huggingface/legion) (subject to upstream terms)
  - [`huggingface/msgboard`](https://github.com/huggingface/msgboard) (Apache-2.0)
- **Benchmark dataset (downloaded on demand by `cuad-opt/scripts/prepare_cuad.py`, not committed):**
  - [CUAD v1 (`theatticusproject/cuad`)](https://huggingface.co/datasets/theatticusproject/cuad) (CC BY 4.0)
