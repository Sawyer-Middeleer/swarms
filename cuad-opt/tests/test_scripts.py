"""Unit tests for script portability, --task-dir bundle selection, redirects, and sample_train syncing."""

from __future__ import annotations

import importlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml

from scripts import _common, prepare_cuad, run_baseline


def _make_export_tar_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = json.dumps({"dev_leaderboard": [], "budget": {"spent_usd": 0.0, "budget_cap_usd": 5.0}}).encode("utf-8")
        info = tarfile.TarInfo(name="export.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_cuad_run_imports_portably_uses_task_dir_bundle_and_follows_export_redirects(
    tmp_path: Path, monkeypatch
) -> None:
    cuad_root = Path(__file__).resolve().parents[1]
    scripts_dir = str((cuad_root / "scripts").resolve())
    # Ensure scripts/ is NOT on sys.path so portable `from scripts.run_baseline import ...` is exercised.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != Path(scripts_dir)])

    run_mod = importlib.import_module("scripts.run")
    importlib.reload(run_mod)

    fake_project = tmp_path / "cuad_proj"
    for td in ("task/agent", "task/agent-no-llm"):
        (fake_project / td / "environment").mkdir(parents=True)
    default_bundle = fake_project / "task" / "agent" / "environment" / "pipeline.bundle"
    target_bundle = fake_project / "task" / "agent-no-llm" / "environment" / "pipeline.bundle"
    default_bundle.write_bytes(b"DEFAULT_AGENT_BUNDLE")
    target_bundle.write_bytes(b"NO_LLM_TASK_BUNDLE")

    monkeypatch.setattr(run_mod, "PROJECT_ROOT", fake_project)
    monkeypatch.setattr(run_mod, "load_env", lambda root=None: {
        "OPENROUTER_API_KEY": "or-test",
        "MSGBOARD_URL": "https://msgboard.test",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_test",
        "CUAD_WORLD_URL": "https://world.test",
        "LEGION_WORLD_TOKEN": "w-tok",
        "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
    })
    monkeypatch.setattr(run_mod, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "deadbeef")
    monkeypatch.setattr(run_mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    recorded: dict[str, Any] = {}
    export_bytes = _make_export_tar_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("https://msgboard.test/_admin/reset"):
            return httpx.Response(200, json={"ok": True})
        if url == "https://msgboard.test/v1/channels" and request.method == "POST":
            return httpx.Response(201, json={"id": 7})
        if url.startswith("https://msgboard.test/v1/channels") and request.method == "GET":
            return httpx.Response(200, json={"channels": [{"id": 7}]})
        if url == "https://msgboard.test/v1/invites":
            return httpx.Response(201, json={"code": "inv-1"})
        if url == "https://msgboard.test/v1/join":
            return httpx.Response(200, json={"token": "bot-tok-1"})
        if url.startswith("https://world.test/_admin/reset"):
            recorded["reset_body"] = request.content
            recorded["reset_headers"] = dict(request.headers)
            return httpx.Response(200, json={"ok": True})
        if url == "https://world.test/_admin/eval_split":
            recorded["baseline_eval"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"ok": True, "result": {"candidate_id": "baseline-v0", "combined_f1": 0.5}})
        if url == "https://world.test/_admin/export":
            return httpx.Response(303, headers={"Location": "https://world.test/_admin/export/blob"})
        if url == "https://world.test/_admin/export/blob":
            recorded["followed_export_redirect"] = True
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = run_mod.main(["--task-dir", "task/agent-no-llm", "--run-id", "test-run-1"])
    assert rc == 0
    assert recorded["reset_body"] == b"NO_LLM_TASK_BUNDLE"
    assert recorded["reset_headers"].get("x-msgboard-url") == "https://msgboard.test"
    assert recorded["reset_headers"].get("x-msgboard-bot-token") == "bot-tok-1"
    assert recorded["reset_headers"].get("x-msgboard-channel-id") == "7"
    assert recorded["baseline_eval"]["candidate_id"] == "baseline-v0"
    assert recorded["baseline_eval"]["split"] == "dev"
    assert recorded["baseline_eval"]["promote_if_pareto"] is False
    assert recorded["followed_export_redirect"] is True
    assert (fake_project / "runs" / "test-run-1" / "export.json").is_file()


def test_starter_run_reset_follows_303_redirect(tmp_path: Path, monkeypatch) -> None:
    starter_run_path = Path(__file__).resolve().parents[2] / "starter" / "scripts" / "run.py"
    spec = importlib.util.spec_from_file_location("starter_run_mod", starter_run_path)
    assert spec is not None and spec.loader is not None
    starter_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter_run)

    fake_proj = tmp_path / "starter_proj"
    fake_proj.mkdir()
    spec_file = fake_proj / "spec.yaml"
    spec_file.write_text("name: starter\n", encoding="utf-8")

    monkeypatch.setattr(starter_run, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(starter_run, "_load_env", lambda: {
        "OPENROUTER_API_KEY": "or-test",
        "MSGBOARD_URL": "https://msgboard.test",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_test",
    })
    monkeypatch.setattr(starter_run.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    seen_redirect = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_redirect
        if str(request.url) == "https://msgboard.test/_admin/reset":
            return httpx.Response(303, headers={"Location": "https://msgboard.test/_admin/reset/done"})
        if str(request.url) == "https://msgboard.test/_admin/reset/done":
            seen_redirect = True
            return httpx.Response(200, json={"ok": True})
        raise AssertionError(f"Unexpected request: {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(starter_run.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = starter_run.main(["--run-id", "starter-r1"])
    assert rc == 0
    assert seen_redirect is True


def test_prepare_cuad_syncs_sample_train_to_all_task_dirs(tmp_path: Path) -> None:
    src = tmp_path / "data" / "sample_train"
    (src / "pdfs").mkdir(parents=True)
    (src / "pdfs" / "train_0001.pdf").write_bytes(b"%PDF-1.4")
    (src / "manifest.json").write_text('[{"doc_id": "train_0001"}]', encoding="utf-8")

    task_root = tmp_path / "task"
    for name in ("agent", "agent-no-llm"):
        env_dir = task_root / name / "environment"
        env_dir.mkdir(parents=True)
        (env_dir / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
        # Plant a stale file to confirm clean replacement.
        stale = env_dir / "sample_train" / "stale.txt"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("stale", encoding="utf-8")

    synced = prepare_cuad.sync_sample_train(src, task_root)
    assert len(synced) == 2
    for name in ("agent", "agent-no-llm"):
        dst = task_root / name / "environment" / "sample_train"
        assert (dst / "pdfs" / "train_0001.pdf").is_file()
        assert (dst / "manifest.json").is_file()
        assert not (dst / "stale.txt").exists()


def test_scaling_figures_is_import_safe_without_plotting_libs(monkeypatch) -> None:
    class _BlockPlotLibs:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
            if fullname.split(".")[0] in ("matplotlib", "numpy"):
                raise ImportError(f"blocked at import time: {fullname}")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockPlotLibs(), *sys.meta_path])
    for mod_name in [
        m
        for m in list(sys.modules)
        if m == "scaling.figures" or m in ("matplotlib", "numpy") or m.startswith(("matplotlib.", "numpy."))
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    mod = importlib.import_module("scaling.figures")
    assert hasattr(mod, "render_scaling_figures")
    assert "matplotlib" not in sys.modules
    assert "numpy" not in sys.modules


def test_run_baseline_does_not_post_redundant_admin_msgboard(tmp_path: Path, monkeypatch) -> None:
    fake_proj = tmp_path / "cuad_proj"
    fake_proj.mkdir()
    bundle = fake_proj / "pipeline.bundle"
    bundle.write_bytes(b"BUNDLE")

    monkeypatch.setattr(run_baseline, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(run_baseline, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "abc1234567")
    monkeypatch.setattr(run_baseline, "load_env", lambda root=None: {
        "CUAD_WORLD_URL": "https://world.test",
        "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
        "MSGBOARD_URL": "https://msgboard.test",
        "MSGBOARD_OPERATOR_TOKEN": "fbt_op",
    })

    calls: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append((request.method, url, dict(request.headers)))
        if url.startswith("https://msgboard.test/_admin/reset"):
            return httpx.Response(200, json={"ok": True})
        if url == "https://msgboard.test/v1/channels" and request.method == "POST":
            return httpx.Response(201, json={"id": 7})
        if url.startswith("https://msgboard.test/v1/channels") and request.method == "GET":
            return httpx.Response(200, json={"channels": [{"id": 7}]})
        if url == "https://msgboard.test/v1/invites":
            return httpx.Response(201, json={"code": "inv-1"})
        if url == "https://msgboard.test/v1/join":
            return httpx.Response(200, json={"token": "bot-tok-1"})
        if url.startswith("https://world.test/_admin/reset"):
            assert request.headers.get("x-msgboard-url") == "https://msgboard.test"
            assert request.headers.get("x-msgboard-bot-token") == "bot-tok-1"
            assert request.headers.get("x-msgboard-channel-id") == "7"
            return httpx.Response(200, json={"ok": True})
        if url == "https://world.test/_admin/msgboard":
            raise AssertionError("Redundant /_admin/msgboard POST must not be called")
        if url == "https://world.test/_admin/eval_split":
            return httpx.Response(200, json={"ok": True, "result": {
                "candidate_id": "baseline-v0",
                "combined_f1": 0.5,
                "presence_f1": 0.6,
                "span_f1": 0.4,
                "hallucination_rate": 0.0,
                "eval_cost_usd": 0.0,
                "usd_per_1k_docs": 0.0,
                "p50_s": 0.1,
                "p95_s": 0.2,
                "error_count": 0,
                "worst_clauses": [],
                "budget": {"remaining_usd": 5.0},
            }})
        raise AssertionError(f"Unexpected call: {request.method} {url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_baseline.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = run_baseline.main(["--run-id", "base-r1", "--mode", "no_llm_accuracy", "--bundle-out", str(bundle)])
    assert rc == 0
    assert not any(url.endswith("/_admin/msgboard") for _, url, _ in calls)


def test_bootstrap_sh_replaces_preexisting_nongit_directories(tmp_path: Path) -> None:
    bash_exe = None
    if sys.platform == "win32":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            bash_exe = str(git_bash)
    if bash_exe is None:
        bash_exe = shutil.which("bash")
    if bash_exe is None:
        pytest.skip("bash executable not available")

    swarms_root = Path(__file__).resolve().parents[2]
    src_bootstrap = swarms_root / "scripts" / "bootstrap.sh"

    repo_root = tmp_path / "swarms_copy"
    (repo_root / "scripts").mkdir(parents=True)
    (repo_root / "patches").mkdir(parents=True)
    shutil.copy2(src_bootstrap, repo_root / "scripts" / "bootstrap.sh")
    (repo_root / "patches" / "legion-modal-backend.patch").write_text("", encoding="utf-8")

    # Pre-create non-git directories (must be cleanly replaced rather than nested by mv).
    for name in ("legion", "msgboard"):
        (repo_root / name).mkdir()
        (repo_root / name / "stale.txt").write_text("leftover", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    git_shim = fake_bin / "git"
    git_shim.write_text(
        "#!/usr/bin/env sh\n"
        "set -eu\n"
        "if [ \"$1\" = \"clone\" ]; then\n"
        "  target=\"$3\"\n"
        "  mkdir -p \"$target/.git\"\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    git_shim.chmod(0o755)

    proc = subprocess.run(
        [
            bash_exe,
            "-c",
            (
                'if command -v cygpath >/dev/null 2>&1; then p="$(cygpath -u "$1")"; else p="$1"; fi; '
                'export PATH="$p:$PATH"; exec bash scripts/bootstrap.sh'
            ),
            "_",
            str(fake_bin),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    for name in ("legion", "msgboard"):
        assert (repo_root / name / ".git").is_dir()
        assert not (repo_root / name / "stale.txt").exists()
        assert not list((repo_root / name).glob(f".{name}.bootstrap.*"))


def test_common_load_env_precedence(tmp_path: Path, monkeypatch) -> None:
    swarms_root = tmp_path / "swarms"
    proj = swarms_root / "cuad-opt"
    infra = swarms_root / "infra"
    proj.mkdir(parents=True)
    infra.mkdir(parents=True)

    (proj / ".env.local").write_text("FROM_SHELL=local\nFROM_LOCAL=local_val\n", encoding="utf-8")
    (infra / ".env.msgboard").write_text(
        "FROM_SHELL=msg\nFROM_LOCAL=msg_val\nFROM_MSGBOARD=msg_only\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FROM_SHELL", "shell_val")
    monkeypatch.delenv("FROM_LOCAL", raising=False)
    monkeypatch.delenv("FROM_MSGBOARD", raising=False)

    env = _common.load_env(proj)
    assert env["FROM_SHELL"] == "shell_val"
    assert env["FROM_LOCAL"] == "local_val"
    assert env["FROM_MSGBOARD"] == "msg_only"


def test_run_py_dry_run_does_not_mutate_bundle_and_rejects_invalid_backend(tmp_path: Path, monkeypatch) -> None:
    run_mod = importlib.import_module("scripts.run")
    fake_proj = tmp_path / "cuad_proj"
    bundle = fake_proj / "task" / "agent-no-llm" / "environment" / "pipeline.bundle"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"ORIGINAL_BUNDLE")
    (fake_proj / "spec-acc-n1.yaml").write_text(
        (Path(__file__).resolve().parents[1] / "spec-acc-n1.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    monkeypatch.setattr(run_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(run_mod, "load_env", lambda root=None: {})

    called = {"bundle": False}

    def _forbid_bundle(*a, **kw):
        called["bundle"] = True
        raise AssertionError("ensure_pipeline_bundle must not run during --dry-run")

    monkeypatch.setattr(run_mod, "ensure_pipeline_bundle", _forbid_bundle)
    monkeypatch.setattr(run_mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="Spec OK", stderr=""))

    rc = run_mod.main(["--agents", "1", "--seed", "1", "--dry-run"])
    assert rc == 0
    assert called["bundle"] is False
    assert bundle.read_bytes() == b"ORIGINAL_BUNDLE"

    with pytest.raises(SystemExit) as exc_info:
        run_mod.main(["--agents", "1", "--backend", "invalid", "--dry-run"])
    assert exc_info.value.code == 2


def test_run_py_reuse_run_adopts_world_mode_rejects_mismatch_and_resolves_task_dir(
    tmp_path: Path, monkeypatch
) -> None:
    run_mod = importlib.import_module("scripts.run")
    cuad_root = Path(__file__).resolve().parents[1]
    fake_proj = tmp_path / "cuad_proj"
    for td in ("task/agent", "task/custom-task"):
        (fake_proj / td / "environment").mkdir(parents=True)
    (fake_proj / "spec.yaml").write_text((cuad_root / "spec.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(run_mod, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(
        run_mod,
        "load_env",
        lambda root=None: {
            "OPENROUTER_API_KEY": "or-test",
            "MSGBOARD_URL": "https://msgboard.test",
            "MSGBOARD_OPERATOR_TOKEN": "fbt_test",
            "CUAD_WORLD_URL": "https://world.test",
            "LEGION_WORLD_TOKEN": "w-tok",
            "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
        },
    )
    monkeypatch.setattr(
        run_mod,
        "ensure_pipeline_bundle",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reuse-run must not rebuild pipeline.bundle")),
    )

    launched_specs: list[Path] = []

    def fake_subprocess(cmd, cwd=None, env=None, check=False):
        launched_specs.append(Path(cmd[cmd.index("legion.controller.localrun") + 1]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_mod.subprocess, "run", fake_subprocess)

    export_bytes = _make_export_tar_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://world.test/_admin/state":
            return httpx.Response(
                200,
                json={
                    "run_id": "base-pareto-1",
                    "mode": "pareto",
                    "min_delta_f1": 0.0,
                    "budget": {"budget_cap_usd": 5.0},
                },
            )
        if url == "https://world.test/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected call: {request.method} {url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    # Explicit mismatched flags must fail with exit 2 before launching Legion.
    assert run_mod.main(["--reuse-run", "base-pareto-1", "--mode", "no_llm_accuracy"]) == 2
    assert run_mod.main(["--reuse-run", "base-pareto-1", "--min-delta-f1", "0.01"]) == 2
    assert run_mod.main(["--reuse-run", "base-pareto-1", "--world-budget", "15.0"]) == 2
    assert launched_specs == []

    # Omitting mode/min-delta/world-budget adopts World's pareto state and resolves --task-dir into spec.resolved.yaml!
    rc = run_mod.main(["--reuse-run", "base-pareto-1", "--agents", "5", "--task-dir", "task/custom-task"])
    assert rc == 0
    assert len(launched_specs) == 1
    resolved_doc = yaml.safe_load(launched_specs[0].read_text(encoding="utf-8"))
    assert Path(resolved_doc["task"]["path"]).resolve() == (fake_proj / "task" / "custom-task").resolve()
    meta = json.loads((fake_proj / "runs" / "base-pareto-1" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "pareto"
    assert meta["min_delta_f1"] == 0.0
    assert meta["world_budget_usd"] == 5.0
    assert meta["spec_path"] == "spec.yaml"


def test_prepare_cuad_upload_modal_splits_volumes_and_runs_prepare_train_texts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv

    import pymupdf as fitz

    from scripts import prepare_train_texts

    cuad_dir = tmp_path / "raw_cuad"
    (cuad_dir / "full_contract_pdf").mkdir(parents=True)
    (cuad_dir / "full_contract_txt").mkdir(parents=True)

    clauses_cfg = {
        "default_preset": "tiny",
        "presets": {"tiny": [{"name": "Governing Law", "description": "Law"}]},
    }
    cfg_path = tmp_path / "clauses.yaml"
    cfg_path.write_text(yaml.safe_dump(clauses_cfg), encoding="utf-8")

    with (cuad_dir / "master_clauses.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Filename", "Governing Law"])
        writer.writeheader()
        for idx in range(56):
            name = f"contract_{idx:03d}.pdf"
            pdf_p = cuad_dir / "full_contract_pdf" / name
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), f"Contract {idx} is governed by Delaware law.")
            doc.save(str(pdf_p))
            doc.close()
            (cuad_dir / "full_contract_txt" / f"contract_{idx:03d}.txt").write_text(
                f"Contract {idx} is governed by Delaware law.", encoding="utf-8"
            )
            writer.writerow({"Filename": name, "Governing Law": "['governed by Delaware law']"})

    data_out = tmp_path / "data_out"
    task_root = tmp_path / "task"
    (task_root / "agent-no-llm" / "environment").mkdir(parents=True)
    (task_root / "agent-no-llm" / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")

    monkeypatch.setattr(prepare_cuad, "CLAUSES_CONFIG", cfg_path)
    monkeypatch.setattr(prepare_cuad, "_ensure_downloaded", lambda: cuad_dir)
    monkeypatch.setattr(prepare_cuad, "DATA_OUT", data_out)
    monkeypatch.setattr(prepare_cuad, "SAMPLE_TRAIN_OUT", data_out / "sample_train")
    monkeypatch.setattr(prepare_cuad, "TASK_ROOT", task_root)
    monkeypatch.setattr(prepare_train_texts, "DATA_DIR", data_out)

    captured_puts: list[tuple[str, list[str], str]] = []
    created_vols: list[str] = []

    def fake_run(cmd, cwd=None, check=False, **kwargs):
        if cmd[:4] == ["uv", "run", "modal", "volume"]:
            op = cmd[4]
            if op == "create":
                created_vols.append(cmd[5])
            elif op == "put":
                vol_name = cmd[6]
                src_dir = Path(cmd[7])
                remote_path = cmd[8]
                files = sorted(p.relative_to(src_dir).as_posix() for p in src_dir.rglob("*") if p.is_file())
                captured_puts.append((vol_name, files, remote_path))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(prepare_cuad.subprocess, "run", fake_run)

    rc = prepare_cuad.main(
        ["--smoke-count", "1", "--dev-count", "2", "--test-count", "2", "--sample-train-count", "2", "--upload-modal"]
    )
    assert rc == 0
    assert (data_out / "train_texts.jsonl").is_file()
    assert set(created_vols) == {"cuad-opt-world-private", "cuad-opt-pdfs", "cuad-opt-train-data"}

    puts_by_vol = {vol: (files, remote) for vol, files, remote in captured_puts}
    assert puts_by_vol["cuad-opt-world-private"][1] == "/private_data"
    priv_files = puts_by_vol["cuad-opt-world-private"][0]
    assert all(m in priv_files for m in ("dev_manifest.json", "smoke_manifest.json", "test_manifest.json", "train_manifest.json"))
    assert any(f.startswith("txts/") for f in priv_files)
    assert not any(f.startswith("pdfs/") for f in priv_files)

    assert puts_by_vol["cuad-opt-pdfs"][1] == "/."
    assert len(puts_by_vol["cuad-opt-pdfs"][0]) == 56

    assert puts_by_vol["cuad-opt-train-data"][1] == "/."
    train_files = puts_by_vol["cuad-opt-train-data"][0]
    assert "train_manifest.json" in train_files
    assert "train_texts.jsonl" in train_files
    train_pdfs = [f for f in train_files if f.startswith("pdfs/")]
    assert len(train_pdfs) == 52
    assert all(Path(f).name.startswith("train_") for f in train_pdfs)
    assert not any(f.startswith("txts/") or "dev_" in f or "test_" in f or "smoke_" in f for f in train_files)


def test_prepare_train_texts_upload_modal_targets_train_data_vol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf as fitz

    from scripts import prepare_train_texts

    data_dir = tmp_path / "data"
    (data_dir / "pdfs").mkdir(parents=True)
    (data_dir / "txts").mkdir(parents=True)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Sample contract text.")
    doc.save(str(data_dir / "pdfs" / "train_0000.pdf"))
    doc.close()
    (data_dir / "txts" / "train_0000.txt").write_text("Sample contract text.", encoding="utf-8")
    (data_dir / "train_manifest.json").write_text(
        json.dumps([{"doc_id": "train_0000", "pdf_rel_path": "pdfs/train_0000.pdf", "txt_rel_path": "txts/train_0000.txt", "gold": {}}]),
        encoding="utf-8",
    )

    monkeypatch.setattr(prepare_train_texts, "DATA_DIR", data_dir)
    cmds: list[list[str]] = []
    monkeypatch.setattr(prepare_train_texts.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(returncode=0))

    rc = prepare_train_texts.main(["--upload-modal", "--profile", "devprof"])
    assert rc == 0
    assert (data_dir / "train_texts.jsonl").is_file()
    assert ["uv", "run", "modal", "volume", "create", "cuad-opt-train-data", "--profile", "devprof"] in cmds
    assert [
        "uv",
        "run",
        "modal",
        "volume",
        "put",
        "--force",
        "cuad-opt-train-data",
        str(data_dir / "train_texts.jsonl"),
        "/train_texts.jsonl",
        "--profile",
        "devprof",
    ] in cmds


def test_archive_run_downloads_from_artifacts_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import archive_run

    fake_proj = tmp_path / "cuad_proj"
    fake_proj.mkdir()
    monkeypatch.setattr(archive_run, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(
        archive_run,
        "load_env",
        lambda root=None: {
            "CUAD_WORLD_URL": "https://world.test",
            "LEGION_WORLD_ADMIN_TOKEN": "a-tok",
            "MODAL_PROFILE": "myprof",
        },
    )

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = json.dumps(
            {
                "dev_leaderboard": [],
                "test_leaderboard": [],
                "artifacts": [{"artifact_name": "clf-v1", "files": ["train.py", "predict.py", "weights.pt"]}],
                "budget": {"spent_usd": 0.0},
            }
        ).encode("utf-8")
        info = tarfile.TarInfo(name="export.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    export_bytes = buf.getvalue()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://world.test/_admin/state":
            return httpx.Response(200, json={"run_id": "r-arch"})
        if str(request.url) == "https://world.test/_admin/export":
            return httpx.Response(200, content=export_bytes)
        raise AssertionError(f"Unexpected HTTP call: {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(archive_run.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    cmds: list[list[str]] = []
    monkeypatch.setattr(archive_run.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(returncode=0))

    rc = archive_run.main(["r-arch", "--skip-msgboard"])
    assert rc == 0
    assert len(cmds) == 2
    assert cmds[0][:8] == [
        "uv",
        "run",
        "modal",
        "volume",
        "get",
        "cuad-opt-artifacts",
        "/r-arch/clf-v1/train.py",
        str(fake_proj / "runs" / "r-arch" / "artifacts_src" / "clf-v1" / "train.py"),
    ]
    assert "--profile" in cmds[0] and "myprof" in cmds[0]


def test_setup_modal_ensures_split_volumes_before_deploy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import modal

    from scripts import setup_modal

    fake_proj = tmp_path / "cuad_proj"
    fake_infra = tmp_path / "infra"
    fake_proj.mkdir()
    fake_infra.mkdir()
    msg_env = fake_infra / ".env.msgboard"
    msg_env.write_text("MSGBOARD_URL=https://mb.test\n", encoding="utf-8")

    monkeypatch.setattr(setup_modal, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(setup_modal, "INFRA_ROOT", fake_infra)
    monkeypatch.setattr(setup_modal, "MSGBOARD_ENV", msg_env)
    monkeypatch.setattr(setup_modal, "LOCAL_ENV", fake_proj / ".env.local")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")

    cmds: list[list[str]] = []
    monkeypatch.setattr(setup_modal.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(
        modal.Cls,
        "from_name",
        staticmethod(lambda app, name: lambda: SimpleNamespace(web=SimpleNamespace(get_web_url=lambda: "https://world.modal.run"))),
    )

    rc = setup_modal.main([])
    assert rc == 0
    vol_creates = [c[5] for c in cmds if c[:5] == ["uv", "run", "modal", "volume", "create"]]
    assert vol_creates == [
        "cuad-opt-world-private",
        "cuad-opt-pdfs",
        "cuad-opt-train-data",
        "cuad-opt-artifacts",
        "cuad-opt-hf-cache",
    ]
    deploy_idx = next(i for i, c in enumerate(cmds) if c[:4] == ["uv", "run", "modal", "deploy"])
    last_vol_idx = max(i for i, c in enumerate(cmds) if c[:5] == ["uv", "run", "modal", "volume", "create"])
    assert last_vol_idx < deploy_idx


def test_watch_imports_portably_and_prefers_shell_env_over_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    cuad_root = Path(__file__).resolve().parents[1]
    scripts_dir = (cuad_root / "scripts").resolve()
    # 1) Direct script execution (`python scripts/watch.py`): cuad_root is absent from sys.path until watch.py inserts it.
    monkeypatch.setattr(
        sys,
        "path",
        [str(scripts_dir), *[p for p in sys.path if Path(p).resolve() not in (scripts_dir, cuad_root.resolve())]],
    )
    direct_spec = importlib.util.spec_from_file_location("watch_direct_mod", scripts_dir / "watch.py")
    assert direct_spec is not None and direct_spec.loader is not None
    direct_mod = importlib.util.module_from_spec(direct_spec)
    direct_spec.loader.exec_module(direct_mod)
    assert str(cuad_root) in sys.path

    # 2) Module import (`python -m scripts.watch`): works with scripts/ stripped from sys.path.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != scripts_dir])
    sys.modules.pop("scripts.watch", None)
    watch_mod = importlib.import_module("scripts.watch")
    importlib.reload(watch_mod)

    swarms_root = tmp_path / "swarms"
    proj = swarms_root / "cuad-opt"
    infra = swarms_root / "infra"
    proj.mkdir(parents=True)
    infra.mkdir(parents=True)
    (proj / ".env.local").write_text(
        "CUAD_WORLD_URL=https://dotenv.example/\nLEGION_WORLD_ADMIN_TOKEN=dotenv-tok\n",
        encoding="utf-8",
    )
    (infra / ".env.msgboard").write_text("CUAD_WORLD_URL=https://msgboard.example/\n", encoding="utf-8")

    monkeypatch.setattr(watch_mod, "PROJECT_ROOT", proj)
    monkeypatch.setenv("CUAD_WORLD_URL", "https://shell.example/")
    monkeypatch.delenv("LEGION_WORLD_ADMIN_TOKEN", raising=False)

    world_url, admin_tok = watch_mod._load_world_creds()
    assert world_url == "https://shell.example"
    assert admin_tok == "dotenv-tok"


def test_watch_fetch_state_only_falls_back_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    watch_mod = importlib.import_module("scripts.watch")
    export_bytes = _make_export_tar_bytes()
    orig_client = httpx.Client

    for status_code, expect_export in ((200, False), (404, True), (401, False), (500, False), (503, False)):
        calls: list[str] = []

        def handler(request: httpx.Request, *, code: int = status_code, log: list[str] = calls) -> httpx.Response:
            log.append(request.url.path)
            if request.url.path == "/_admin/state":
                if code == 200:
                    return httpx.Response(200, json={"run_id": "state-ok", "budget": {"spent_usd": 1.0, "budget_cap_usd": 15.0}})
                return httpx.Response(code, json={"ok": False})
            if request.url.path == "/_admin/export":
                return httpx.Response(200, content=export_bytes)
            raise AssertionError(f"Unexpected path: {request.url.path}")

        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(watch_mod.httpx, "Client", lambda *, _t=transport, **kw: orig_client(transport=_t, **kw))

        if status_code in (200, 404):
            state = watch_mod._fetch_state("https://world.test", "tok")
            if status_code == 200:
                assert state["run_id"] == "state-ok"
                assert calls == ["/_admin/state"]
            else:
                assert state["budget"]["budget_cap_usd"] == 5.0
                assert calls == ["/_admin/state", "/_admin/export"]
        else:
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                watch_mod._fetch_state("https://world.test", "tok")
            assert exc_info.value.response.status_code == status_code
            assert calls == ["/_admin/state"]
            assert expect_export is False


def test_watch_create_web_app_and_dashboard_reset_clearing(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    watch_mod = importlib.import_module("scripts.watch")
    monkeypatch.setattr(watch_mod, "_load_world_creds", lambda: ("https://world.test", "a-tok"))
    monkeypatch.setattr(
        watch_mod,
        "_fetch_state",
        lambda url, tok: {
            "run_id": "run-live-1",
            "mode": "no_llm_accuracy",
            "budget": {"spent_usd": 0.0, "budget_cap_usd": 15.0},
            "dev_leaderboard": [],
            "candidates": [],
            "artifacts": [],
        },
    )

    client = TestClient(watch_mod._create_web_app())
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "cuad-opt Live Dashboard" in r_index.text

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    assert r_state.json()["run_id"] == "run-live-1"

    html = watch_mod._DASHBOARD_HTML
    assert "((b.spent_usd || 0) / Math.max(0.01, b.budget_cap_usd || 0))" in html
    # Verify reset clearing when dev, pareto, arts, or smokes arrays become empty.
    dev_reset_tail = html.split("if(dev.length){", 1)[1].split("const smokeCount", 1)[0]
    assert "} else {" in dev_reset_tail
    for elem_id in ("best-f1", "best-f1-sub", "c3-label", "best-cost", "best-cost-sub"):
        assert f"getElementById('{elem_id}').textContent = " in dev_reset_tail.rsplit("} else {", 1)[1]
    assert "if(pareto.length){" in dev_reset_tail
    pareto_tail = dev_reset_tail.split("if(pareto.length){", 1)[1]
    assert "getElementById('best-cost').textContent = '-'" in pareto_tail
    assert "getElementById('best-cost-sub').textContent = '-'" in pareto_tail

    art_block = html.split("if(arts.length){", 1)[1].split("const smokes =", 1)[0]
    assert "artCard.style.display = 'none';" in art_block
    assert "getElementById('art-body').innerHTML = '';" in art_block

    smoke_block = html.split("if(smokes.length){", 1)[1].split("} catch(e){", 1)[0]
    assert "smokeCard.style.display = 'none';" in smoke_block
    assert "getElementById('smoke-body').innerHTML = '';" in smoke_block


def test_run_baseline_defaults_match_accuracy_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_proj = tmp_path / "cuad_proj"
    fake_proj.mkdir()
    bundle = fake_proj / "pipeline.bundle"
    bundle.write_bytes(b"BUNDLE")

    monkeypatch.setattr(run_baseline, "PROJECT_ROOT", fake_proj)
    monkeypatch.setattr(run_baseline, "ensure_pipeline_bundle", lambda out_path, ref="HEAD": "abc1234567")
    monkeypatch.setattr(
        run_baseline,
        "load_env",
        lambda root=None: {"CUAD_WORLD_URL": "https://world.test", "LEGION_WORLD_ADMIN_TOKEN": "a-tok"},
    )

    reset_params: dict[str, str] = {}
    eval_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/_admin/reset":
            reset_params.update(dict(request.url.params))
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/_admin/eval_split":
            payload = json.loads(request.content.decode("utf-8"))
            eval_payloads.append(payload)
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": {
                        "candidate_id": payload["candidate_id"],
                        "combined_f1": 0.45,
                        "presence_f1": 0.50,
                        "span_f1": 0.40,
                        "hallucination_rate": 0.0,
                        "eval_cost_usd": 0.0,
                        "usd_per_1k_docs": 0.0,
                        "p50_s": 0.1,
                        "p95_s": 0.2,
                        "error_count": 0,
                        "worst_clauses": [],
                        "budget": {"remaining_usd": 15.0},
                    },
                },
            )
        raise AssertionError(f"Unexpected call: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(run_baseline.httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    rc = run_baseline.main(["--run-id", "base-defaults", "--bundle-out", str(bundle)])
    assert rc == 0
    assert reset_params["mode"] == "no_llm_accuracy"
    assert reset_params["min_delta_f1"] == "0.005"
    assert reset_params["budget_cap_usd"] == "15.0"
    assert [p["candidate_id"] for p in eval_payloads] == ["baseline-v0"]


def test_extract_read_pdf_text_reads_each_page_once_and_skips_blank_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf as fitz

    monkeypatch.setitem(sys.modules, "rank_bm25", SimpleNamespace(BM25Okapi=object))
    pipeline_pkg_root = Path(__file__).resolve().parents[1] / "pipeline"
    if str(pipeline_pkg_root) not in sys.path:
        monkeypatch.syspath_prepend(str(pipeline_pkg_root))
    sys.modules.pop("cuad_pipeline.extract", None)
    extract_mod = importlib.import_module("cuad_pipeline.extract")

    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Page one contract header")
    doc.new_page()  # blank page
    doc.new_page().insert_text((72, 72), "Page three governing law")
    doc.save(str(pdf_path))
    doc.close()

    real_open = fitz.open
    page_calls: list[int] = []
    closed = {"flag": False}

    class _CountingPage:
        def __init__(self, page: Any, idx: int) -> None:
            self._page = page
            self._idx = idx

        def get_text(self, mode: str = "text") -> str:
            assert mode == "text"
            page_calls.append(self._idx)
            return self._page.get_text(mode)

    class _CountingDoc:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __iter__(self):
            for idx, page in enumerate(self._inner):
                yield _CountingPage(page, idx)

        def close(self) -> None:
            closed["flag"] = True
            self._inner.close()

    monkeypatch.setattr(extract_mod.fitz, "open", lambda path: _CountingDoc(real_open(path)))

    out = extract_mod._read_pdf_text(pdf_path)
    assert page_calls == [0, 1, 2]
    assert closed["flag"] is True
    assert out == "Page one contract header\n\nPage three governing law"
