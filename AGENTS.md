# Working in `swarms`

Read [README.md](README.md) for workspace layout, Modal hosting, and how to launch or retire swarm projects.

## Repository layout

- `cuad-opt/` — Verifiable multi-agent optimization benchmark and swarm on 502 CUAD commercial contract PDFs, including World API (`services/`), launchers (`scripts/`), starter pipeline (`pipeline/`), specs/prompts, tests (`tests/`), and experiment reports (`reports/`).
- `infra/` — Project-agnostic Modal hosting for shared `swarm-msgboard` (`msgboard_app.py`, `setup_msgboard.py`). Keep domain logic out of `infra/`.
- `starter/` — Copy-to-start template for new Modal-backed swarm projects.
- `patches/` — Pinned upstream patches (such as `patches/legion-modal-backend.patch` for `huggingface/legion`).
- `scripts/bootstrap.sh` — Clones pinned `legion/` (with `patches/legion-modal-backend.patch` applied) and `msgboard/` checkouts on a fresh machine or sandbox.

## Running checks & tests

Bootstrap `legion/` once on a fresh checkout if it is not present, then sync `cuad-opt` dev dependencies and run `ruff check` and `pytest`:

```bash
./scripts/bootstrap.sh
cd cuad-opt
uv sync --frozen --extra dev
uv run --frozen --extra dev ruff check ..
PYTHONPATH=".:../legion/src" uv run --frozen --extra dev pytest -v
```

Windows PowerShell equivalents (run from repo root using Git Bash for bootstrap):

```powershell
# If Windows reports "dubious ownership" on the repo directory:
git config --global --add safe.directory C:/Users/sawmi/swarms

bash ./scripts/bootstrap.sh
cd cuad-opt
uv sync --frozen --extra dev
uv run --frozen --extra dev ruff check ..
$env:PYTHONPATH = ".;..\legion\src"
uv run --frozen --extra dev pytest -v
```

## Rules

- **Never commit secrets or raw datasets.** Keep `.env*`, credentials, `.legion/` trajectories, `cuad-opt/data/` PDFs, and `cuad-opt/runs/` exports gitignored.
- **Stop Modal sandboxes between runs.** Before launching a fresh experiment, stop `cuad-opt-sandboxes` (or `<project>-sandboxes`) so lingering cloud containers cannot leak into the next run.
- **Keep published artifacts immutable.** Never overwrite an existing trained artifact name on the shared Modal volume; use versioned names (`-v2`, `-v3`).
- **Land changes via branches and PRs.** Keep `main` clean and verify tests pass before opening a PR.
