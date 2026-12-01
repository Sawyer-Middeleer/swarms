"""Modal App (`cuad-opt-services`): CuadOptWorld + metered OpenRouter proxy + parallel eval workers + L4 GPU Docling & trainer.

Deploy from `cuad-opt/`:
    uv run modal deploy services/modal_app.py

Required Modal Secret (`cuad-opt-secrets`):
    OPENROUTER_API_KEY       - OpenRouter key used ONLY inside the metered proxy
    LEGION_WORLD_TOKEN       - shared secret for Legion World API v1
    LEGION_WORLD_ADMIN_TOKEN - admin secret for /_admin/* routes
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import modal

from services.common import _copy2_force, _rmtree_force, _sqlite_backup
from services.http_app import (
    OPENROUTER_ALLOWED_PATHS,
    AsyncRWLock,
    build_world_asgi,
    validate_artifact_name,
    validate_doc_rel_path,
    validate_pages,
)
from services.pricing import (
    DOCLING_MIN_RESERVE_USD,
    GPU_TRAIN_RESERVE_USD,
    INFER_MIN_RESERVE_USD,
    JEV_INPUT_USD_PER_TOKEN,
    JEV_MIN_RESERVE_USD,
    L4_USD_PER_SECOND,
    OPENROUTER_BASE,
    OPENROUTER_MIN_RESERVE_USD,
    TYPESAFE_SYSTEMONE_URL,
    _extract_openrouter_usage,
    _load_openrouter_pricing,
    compute_cold_openrouter_cost,
    estimate_openrouter_reservation,
    fallback_openrouter_rates,
)

__all__ = [
    "APP_NAME",
    "ARTIFACTS_VOL_NAME",
    "ArtifactInfer",
    "AsyncRWLock",
    "DOCLING_MIN_RESERVE_USD",
    "DoclingParser",
    "GPU_TRAIN_RESERVE_USD",
    "HF_CACHE_VOL_NAME",
    "INFER_MIN_RESERVE_USD",
    "JEV_INPUT_USD_PER_TOKEN",
    "JEV_MIN_RESERVE_USD",
    "L4_USD_PER_SECOND",
    "OPENROUTER_ALLOWED_PATHS",
    "OPENROUTER_BASE",
    "OPENROUTER_MIN_RESERVE_USD",
    "PDFS_VOL_NAME",
    "SECRET_NAME",
    "TRAIN_DATA_VOL_NAME",
    "TYPESAFE_SYSTEMONE_URL",
    "WORLD_PRIVATE_VOL_NAME",
    "WorldService",
    "_copy2_force",
    "_dir_sig",
    "_extract_openrouter_usage",
    "_load_openrouter_pricing",
    "_rmtree_force",
    "_run_training_impl",
    "_sqlite_backup",
    "app",
    "artifacts_vol",
    "build_world_asgi",
    "compute_cold_openrouter_cost",
    "cuad_secret",
    "estimate_openrouter_reservation",
    "eval_doc_worker",
    "fallback_openrouter_rates",
    "hf_cache_vol",
    "infer_artifact_gpu",
    "parse_pdf_docling_gpu",
    "pdfs_vol",
    "run_training_cpu",
    "run_training_gpu",
    "train_data_vol",
    "validate_artifact_name",
    "validate_doc_rel_path",
    "validate_pages",
    "world_private_vol",
]

APP_NAME = "cuad-opt-services"
SECRET_NAME = "cuad-opt-secrets"

WORLD_PRIVATE_VOL_NAME = "cuad-opt-world-private"
PDFS_VOL_NAME = "cuad-opt-pdfs"
TRAIN_DATA_VOL_NAME = "cuad-opt-train-data"
ARTIFACTS_VOL_NAME = "cuad-opt-artifacts"
HF_CACHE_VOL_NAME = "cuad-opt-hf-cache"

app = modal.App(APP_NAME)
world_private_vol = modal.Volume.from_name(WORLD_PRIVATE_VOL_NAME, create_if_missing=True)
pdfs_vol = modal.Volume.from_name(PDFS_VOL_NAME, create_if_missing=True)
train_data_vol = modal.Volume.from_name(TRAIN_DATA_VOL_NAME, create_if_missing=True)
artifacts_vol = modal.Volume.from_name(ARTIFACTS_VOL_NAME, create_if_missing=True)
hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)
cuad_secret = modal.Secret.from_name(SECRET_NAME)

# --------------------------------------------------------------------------- Images
_base_world_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "fastapi>=0.115",
        "uvicorn>=0.30",
        "pydantic>=2.7",
        "httpx>=0.27",
        "pyyaml>=6.0",
        "rapidfuzz>=3.9",
        "huggingface_hub>=1.0",
        "tomli>=2",
        "typer>=0.12",
        "packaging>=24",
    )
    .env({"PYTHONPATH": "/app"})
)

_base_eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgomp1")
    .pip_install(
        "pymupdf>=1.25",
        "pdfplumber>=0.11",
        "pypdf>=5.0",
        "rank-bm25>=0.2.2",
        "scikit-learn>=1.5",
        "lightgbm>=4.5",
        "numpy>=1.26",
        "scipy>=1.13",
        "pydantic>=2.7",
        "pydantic-ai>=0.1",
        "openai>=1.60",
        "httpx>=0.27",
        "rapidfuzz>=3.9",
        "joblib>=1.4",
    )
    .env({"PYTHONPATH": "/app"})
)

_base_docling_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("docling>=2.25", "pymupdf>=1.25", "pypdf>=5.0")
    .env(
        {
            "PYTHONPATH": "/app",
            "HF_HOME": "/vol/hf_cache/huggingface",
            "DOCLING_CACHE_DIR": "/vol/hf_cache/docling",
            "TORCH_HOME": "/vol/hf_cache/torch",
        }
    )
)

_base_gpu_ml_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgomp1")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.48",
        "sentence-transformers>=3.3",
        "accelerate>=1.2",
        "peft>=0.14",
        "datasets>=3.2",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "tiktoken>=0.8",
        "scikit-learn>=1.5",
        "lightgbm>=4.5",
        "pymupdf>=1.25",
        "rank-bm25>=0.2.2",
        "rapidfuzz>=3.9",
        "joblib>=1.4",
    )
    .env(
        {
            "PYTHONPATH": "/app",
            "HF_HOME": "/vol/hf_cache/huggingface",
            "TORCH_HOME": "/vol/hf_cache/torch",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

if modal.is_local():
    _project_root = Path(__file__).resolve().parents[1]
    _swarms_root = _project_root.parent
    _legion_src = _swarms_root / "legion" / "src" / "legion"
    _services_src = _project_root / "services"
    _config_src = _project_root / "config"

    world_image = (
        _base_world_image.add_local_dir(str(_legion_src), remote_path="/app/legion")
        .add_local_dir(str(_services_src), remote_path="/app/services")
        .add_local_dir(str(_config_src), remote_path="/app/config")
    )
    eval_image = _base_eval_image.add_local_dir(str(_services_src), remote_path="/app/services")
    docling_image = _base_docling_image.add_local_dir(str(_services_src), remote_path="/app/services")
    gpu_ml_image = _base_gpu_ml_image.add_local_dir(str(_services_src), remote_path="/app/services")
else:
    world_image = _base_world_image
    eval_image = _base_eval_image
    docling_image = _base_docling_image
    gpu_ml_image = _base_gpu_ml_image


def _dir_sig(root: Path) -> tuple[tuple[str, int, int], ...]:
    if not root.exists():
        return ()
    items: list[tuple[str, int, int]] = []
    for p in root.rglob("*"):
        if p.is_file():
            st = p.stat()
            items.append((str(p.relative_to(root)), st.st_mtime_ns, st.st_size))
    items.sort()
    return tuple(items)


# --------------------------------------------------------------------------- 1. Parallel Doc Eval Worker
@app.function(
    image=eval_image,
    cpu=2.0,
    memory=2048,
    max_containers=10,
    volumes={
        "/vol/pdfs": pdfs_vol.with_mount_options(read_only=True),
        "/vol/artifacts": artifacts_vol.with_mount_options(read_only=True),
    },
    timeout=300,
    scaledown_window=60,
)
def eval_doc_worker(
    repo_tar: bytes,
    doc_rel_path: str,
    doc_id: str,
    clauses_dicts: list[dict[str, str]],
    run_id: str,
    proxy_base_url: str,
    world_base_url: str,
    eval_token: str,
    extra_env: dict[str, str],
    *,
    vol_root: Path = Path("/vol"),
) -> dict[str, Any]:
    """Run candidate `cuad_pipeline.extract()` on one CUAD PDF inside an isolated container."""
    import httpx

    if not modal.is_local():
        pdfs_vol.reload()
        artifacts_vol.reload()
    t0 = time.monotonic()
    # Isolate per-eval env overrides so warm Modal containers never leak CUAD_BASELINE_MODEL across candidates.
    managed_keys = {"CUAD_BASELINE_MODEL", "CUAD_MODEL", *(str(k) for k in (extra_env or {}))}
    saved_env = {k: os.environ.get(k) for k in managed_keys}
    for k in ("CUAD_BASELINE_MODEL", "CUAD_MODEL"):
        os.environ.pop(k, None)
    for k, v in (extra_env or {}).items():
        os.environ[str(k)] = str(v)

    added_sys_path: str | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="cuad-eval-") as tmp:
            cand_dir = Path(tmp) / "pipeline"
            cand_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(repo_tar), mode="r:gz") as tar:
                tar.extractall(path=cand_dir, filter="data")

            added_sys_path = str(cand_dir)
            if added_sys_path not in sys.path:
                sys.path.insert(0, added_sys_path)

            # Evict any cached cuad_pipeline modules between calls on a warm container.
            for mod_name in [m for m in list(sys.modules) if m == "cuad_pipeline" or m.startswith("cuad_pipeline.")]:
                del sys.modules[mod_name]

            try:
                from cuad_pipeline.contract import ClauseSpec, RuntimeContext
                from cuad_pipeline.extract import extract

                def _call_docling(pdf_path: Path, pages: list[int] | None = None) -> dict[str, Any]:
                    if not world_base_url:
                        raise RuntimeError("world_base_url unavailable for metered Docling call")
                    rel = pdf_path.resolve().relative_to(vol_root.resolve()).as_posix()
                    with httpx.Client(timeout=300.0, follow_redirects=True) as client:
                        resp = client.post(
                            f"{world_base_url.rstrip('/')}/_gpu/docling",
                            headers={"Authorization": f"Bearer {eval_token}"},
                            json={"doc_rel_path": rel, "doc_id": doc_id, "pages": pages},
                        )
                        if resp.status_code == 402:
                            raise RuntimeError(f"Budget exceeded: {resp.text}")
                        resp.raise_for_status()
                        return resp.json()

                def _call_infer(artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
                    if not world_base_url:
                        raise RuntimeError("world_base_url unavailable for metered GPU inference")
                    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
                        resp = client.post(
                            f"{world_base_url.rstrip('/')}/_gpu/infer",
                            headers={"Authorization": f"Bearer {eval_token}"},
                            json={"artifact_name": artifact_name, "doc_id": doc_id, "payload": payload},
                        )
                        if resp.status_code == 402:
                            raise RuntimeError(f"Budget exceeded: {resp.text}")
                        resp.raise_for_status()
                        return resp.json()

                def _call_jev(
                    state: str,
                    questions: dict[str, Any],
                    model: str = "jev-latest",
                    long_context: bool = False,
                ) -> dict[str, Any]:
                    if not world_base_url:
                        raise RuntimeError("world_base_url unavailable for metered TypeSafe Jev call")
                    hdrs = {"Authorization": f"Bearer {eval_token}", "X-Cuad-Doc-Id": doc_id}
                    if long_context:
                        hdrs["TypeSafe-Danger-Zone-Long-Context"] = "true"
                    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                        resp = client.post(
                            f"{world_base_url.rstrip('/')}/proxy/typesafe/v1/systemone",
                            headers=hdrs,
                            json={"model": model, "state": state, "questions": questions},
                        )
                        if resp.status_code == 402:
                            raise RuntimeError(f"Budget exceeded: {resp.text}")
                        resp.raise_for_status()
                        return resp.json()

                clauses = [ClauseSpec(name=c["name"], description=c.get("description", "")) for c in clauses_dicts]
                artifacts_dir = vol_root / "artifacts" / run_id
                ctx = RuntimeContext(
                    openai_base_url=proxy_base_url,
                    openai_api_key=eval_token,
                    doc_id=doc_id,
                    artifacts_dir=artifacts_dir if artifacts_dir.exists() else None,
                    _docling_fn=_call_docling,
                    _infer_fn=_call_infer,
                    _jev_fn=_call_jev,
                )
                pdf_path = vol_root / doc_rel_path
                preds = extract(pdf_path, clauses, ctx)
                clean_preds: dict[str, list[str]] = {}
                for c in clauses:
                    vals = preds.get(c.name, []) if isinstance(preds, dict) else []
                    if isinstance(vals, str):
                        vals = [vals] if vals.strip() else []
                    clean_preds[c.name] = [str(v).strip() for v in vals if str(v).strip()]
                return {
                    "doc_id": doc_id,
                    "predictions": clean_preds,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "error": "",
                }
            except Exception as exc:
                return {
                    "doc_id": doc_id,
                    "predictions": {c["name"]: [] for c in clauses_dicts},
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }
    finally:
        if added_sys_path is not None:
            sys.path[:] = [p for p in sys.path if p != added_sys_path]
        for mod_name in [m for m in list(sys.modules) if m == "cuad_pipeline" or m.startswith("cuad_pipeline.")]:
            del sys.modules[mod_name]
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# --------------------------------------------------------------------------- 2. Metered Modal L4 Docling Parser
@app.cls(
    image=docling_image,
    gpu="L4",
    max_containers=2,
    volumes={
        "/vol/pdfs": pdfs_vol.with_mount_options(read_only=True),
        "/vol/hf_cache": hf_cache_vol,
    },
    timeout=300,
    scaledown_window=60,
)
class DoclingParser:
    @modal.enter()
    def startup(self) -> None:
        self._converter: Any = None
        self._hf_cache_sig: tuple[tuple[str, int, int], ...] | None = None
        if not hasattr(self, "_pdfs_root"):
            self._pdfs_root = Path("/vol")
        if not hasattr(self, "_hf_cache_root"):
            self._hf_cache_root = Path("/vol/hf_cache")
        if not modal.is_local():
            hf_cache_vol.reload()
            before_sig = _dir_sig(self._hf_cache_root)
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
            after_sig = _dir_sig(self._hf_cache_root)
            if after_sig != before_sig:
                hf_cache_vol.commit()
            self._hf_cache_sig = after_sig

    @modal.method()
    def parse(self, doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
        """Parse a CUAD PDF (or specific 1-indexed pages) on L4 GPU via Docling."""
        pdfs_root = getattr(self, "_pdfs_root", Path("/vol"))
        hf_cache_root = getattr(self, "_hf_cache_root", Path("/vol/hf_cache"))
        clean_rel = validate_doc_rel_path(doc_rel_path, pdfs_root)
        parts = PurePosixPath(clean_rel).parts
        if len(parts) < 2 or parts[0] != "pdfs":
            raise ValueError("doc_rel_path must stay within pdfs/")
        clean_pages = validate_pages(pages)

        import fitz

        t0 = time.monotonic()
        if not modal.is_local():
            pdfs_vol.reload()
        src_path = pdfs_root / clean_rel
        with tempfile.TemporaryDirectory(prefix="docling-") as tmp:
            target = src_path
            src_doc = fitz.open(str(src_path))
            total_pages = len(src_doc)
            parsed_pages: list[int]
            if clean_pages:
                keep = sorted({p for p in clean_pages if 1 <= p <= total_pages})
                if not keep:
                    src_doc.close()
                    return {"markdown": "", "page_count": total_pages, "parsed_pages": [], "elapsed_s": 0.0}
                sliced = fitz.open()
                for p in keep:
                    sliced.insert_pdf(src_doc, from_page=p - 1, to_page=p - 1)
                target = Path(tmp) / "slice.pdf"
                sliced.save(str(target))
                sliced.close()
                parsed_pages = keep
            else:
                parsed_pages = list(range(1, total_pages + 1))
            src_doc.close()

            if getattr(self, "_converter", None) is None:
                from docling.document_converter import DocumentConverter

                self._converter = DocumentConverter()
            conv = self._converter.convert(str(target))
            markdown = conv.document.export_to_markdown()

        elapsed_s = time.monotonic() - t0
        if not modal.is_local():
            new_sig = _dir_sig(hf_cache_root)
            if new_sig != getattr(self, "_hf_cache_sig", None):
                hf_cache_vol.commit()
                self._hf_cache_sig = new_sig
        return {
            "markdown": markdown,
            "page_count": total_pages,
            "parsed_pages": parsed_pages,
            "elapsed_s": round(elapsed_s, 3),
        }


parse_pdf_docling_gpu = DoclingParser().parse


# --------------------------------------------------------------------------- 3. Metered Modal L4 Trainer & Artifact Inference
def _run_training_impl(
    run_id: str,
    artifact_name: str,
    train_script: str,
    predict_script: str,
    *,
    artifacts_root: Path = Path("/vol/artifacts"),
    train_data_root: Path = Path("/vol/train_data"),
    reload_fn: Callable[[], None] | None = None,
    commit_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if reload_fn is not None:
        reload_fn()
    elif not modal.is_local():
        train_data_vol.reload()

    t0 = time.monotonic()
    art_dir = artifacts_root / run_id / artifact_name
    art_dir.mkdir(parents=True, exist_ok=True)

    train_file = art_dir / "train.py"
    train_file.write_text(train_script, encoding="utf-8")
    if predict_script.strip():
        (art_dir / "predict.py").write_text(predict_script, encoding="utf-8")

    env = dict(os.environ)
    env["CUAD_DATA_DIR"] = str(train_data_root)
    env["CUAD_TRAIN_MANIFEST"] = str(train_data_root / "train_manifest.json")
    env["CUAD_TRAIN_TEXTS"] = str(train_data_root / "train_texts.jsonl")
    env["CUAD_ARTIFACT_DIR"] = str(art_dir)

    try:
        proc = subprocess.run(
            [sys.executable, str(train_file)],
            cwd=str(art_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        _rmtree_force(art_dir)
        raise

    elapsed_s = time.monotonic() - t0
    combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        _rmtree_force(art_dir)
        return {
            "exit_code": proc.returncode,
            "elapsed_s": round(elapsed_s, 3),
            "stdout_tail": combined_out[-4000:],
            "files": [],
        }

    if commit_fn is not None:
        commit_fn()
    elif not modal.is_local():
        artifacts_vol.commit()

    files = sorted(str(p.relative_to(art_dir)) for p in art_dir.rglob("*") if p.is_file())
    return {
        "exit_code": proc.returncode,
        "elapsed_s": round(elapsed_s, 3),
        "stdout_tail": combined_out[-4000:],
        "files": files,
    }


@app.function(
    image=gpu_ml_image,
    gpu="L4",
    max_containers=2,
    volumes={
        "/vol/train_data": train_data_vol.with_mount_options(read_only=True),
        "/vol/artifacts": artifacts_vol,
        "/vol/hf_cache": hf_cache_vol,
    },
    timeout=900,
    scaledown_window=30,
)
def run_training_gpu(run_id: str, artifact_name: str, train_script: str, predict_script: str = "") -> dict[str, Any]:
    return _run_training_impl(run_id, artifact_name, train_script, predict_script)


@app.function(
    image=eval_image,
    cpu=4.0,
    memory=4096,
    max_containers=2,
    volumes={
        "/vol/train_data": train_data_vol.with_mount_options(read_only=True),
        "/vol/artifacts": artifacts_vol,
    },
    timeout=600,
    scaledown_window=60,
)
def run_training_cpu(run_id: str, artifact_name: str, train_script: str, predict_script: str = "") -> dict[str, Any]:
    return _run_training_impl(run_id, artifact_name, train_script, predict_script)


@app.cls(
    image=gpu_ml_image,
    gpu="L4",
    max_containers=2,
    volumes={
        "/vol/artifacts": artifacts_vol.with_mount_options(read_only=True),
        "/vol/hf_cache": hf_cache_vol,
    },
    timeout=120,
    scaledown_window=60,
)
class ArtifactInfer:
    @modal.enter()
    def startup(self) -> None:
        self._mod_cache: dict[tuple[str, str, int], Any] = {}
        if not hasattr(self, "_artifacts_root"):
            self._artifacts_root = Path("/vol/artifacts")
        if not modal.is_local():
            artifacts_vol.reload()
            hf_cache_vol.reload()

    @modal.method()
    def infer(self, run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run `/vol/artifacts/<run_id>/<artifact_name>/predict.py:predict(artifact_dir, payload)` on L4 GPU."""
        import importlib.util

        clean_name = validate_artifact_name(artifact_name)
        t0 = time.monotonic()
        artifacts_root = getattr(self, "_artifacts_root", Path("/vol/artifacts"))
        run_root = (artifacts_root / run_id).resolve()
        art_dir = (run_root / clean_name).resolve()
        if not art_dir.is_relative_to(run_root):
            raise ValueError("artifact_name escaped artifacts directory")
        predict_path = art_dir / "predict.py"
        if not predict_path.is_file() and not modal.is_local():
            artifacts_vol.reload()
        if not predict_path.is_file():
            raise FileNotFoundError(f"predict.py not found in artifact {clean_name!r}")

        if not hasattr(self, "_mod_cache"):
            self._mod_cache = {}
        mtime_ns = predict_path.stat().st_mtime_ns
        cache_key = (run_id, clean_name, mtime_ns)
        mod = self._mod_cache.get(cache_key)
        if mod is None:
            spec = importlib.util.spec_from_file_location(f"cuad_art_{clean_name}", str(predict_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load {predict_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._mod_cache[cache_key] = mod
        result = mod.predict(art_dir, payload)
        elapsed_s = time.monotonic() - t0
        return {"result": result, "elapsed_s": round(elapsed_s, 3)}


infer_artifact_gpu = ArtifactInfer().infer


# --------------------------------------------------------------------------- 4. WorldService (World API + Metered Proxy + Admin)
@app.cls(
    image=world_image,
    cpu=1.0,
    memory=1024,
    max_containers=1,
    scaledown_window=90,
    volumes={
        "/vol/private": world_private_vol,
        "/vol/artifacts": artifacts_vol,
    },
    secrets=[cuad_secret],
)
@modal.concurrent(max_inputs=100)
class WorldService:
    @modal.enter()
    def startup(self) -> None:
        import yaml

        self.world_token = os.environ["LEGION_WORLD_TOKEN"].strip()
        self.admin_token = os.environ["LEGION_WORLD_ADMIN_TOKEN"].strip()
        self.openrouter_key = os.environ["OPENROUTER_API_KEY"].strip()
        self.typesafe_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        self._model_pricing = _load_openrouter_pricing()
        self.vol_root = Path("/vol/private/world")
        self.local_root = Path("/tmp/cuad-world")
        self.data_root = Path("/vol/private/private_data")
        self.artifacts_root = Path("/vol/artifacts")
        self.vol_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._sync_lock = threading.RLock()
        self._rwlock = AsyncRWLock()

        clauses_cfg = yaml.safe_load(Path("/app/config/clauses.yaml").read_text(encoding="utf-8"))
        preset = clauses_cfg.get("default_preset", "core_15")
        self.clauses = clauses_cfg["presets"][preset]

        self._run_id, self._budget_cap_usd, self._msgboard_cfg, self._mode, self._min_delta_f1 = self._read_active_meta()
        self._restore_local()
        self._world = self._make_world(self._run_id, self._budget_cap_usd, self._mode, self._min_delta_f1)
        self._inner = self._build_world_asgi(self._world)

    def _read_active_meta(self) -> tuple[str, float, dict[str, Any], str, float]:
        world_private_vol.reload()
        marker = self.vol_root / "active_run.json"
        if marker.exists():
            data = json.loads(marker.read_text(encoding="utf-8"))
            return (
                str(data.get("run_id") or "default"),
                float(data.get("budget_cap_usd", 5.0)),
                dict(data.get("msgboard") or {}),
                str(data.get("mode") or "pareto"),
                float(data.get("min_delta_f1", 0.0)),
            )
        return "default", 5.0, {}, "pareto", 0.0

    def _write_active_meta(
        self,
        run_id: str,
        budget_cap_usd: float,
        msgboard_cfg: dict[str, Any] | None = None,
        mode: str | None = None,
        min_delta_f1: float | None = None,
    ) -> None:
        marker = self.vol_root / "active_run.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        cfg = self._msgboard_cfg if msgboard_cfg is None else msgboard_cfg
        m = self._mode if mode is None else mode
        md = self._min_delta_f1 if min_delta_f1 is None else float(min_delta_f1)
        marker.write_text(
            json.dumps({"run_id": run_id, "budget_cap_usd": budget_cap_usd, "msgboard": cfg, "mode": m, "min_delta_f1": md}),
            encoding="utf-8",
        )

    def _restore_local(self) -> None:
        world_private_vol.reload()
        src = self.vol_root / "runs" / self._run_id
        dst = self.local_root / "runs" / self._run_id
        if src.exists():
            if dst.exists():
                _rmtree_force(dst)
            shutil.copytree(src, dst)

    def _persist_to_vol(self) -> None:
        with self._sync_lock:
            run_local = self.local_root / "runs" / self._run_id
            run_vol = self.vol_root / "runs" / self._run_id
            world = getattr(self, "_world", None)
            db_lock = getattr(world, "_db_lock", None) if world is not None else None
            git_lock = getattr(world, "_git_lock", None) if world is not None else None

            if (run_local / "world.db").exists():
                if db_lock is not None:
                    with db_lock:
                        _sqlite_backup(run_local / "world.db", run_vol / "world.db")
                else:
                    _sqlite_backup(run_local / "world.db", run_vol / "world.db")

            local_git = run_local / "pipeline.git"
            if local_git.exists():
                vol_git = run_vol / "pipeline.git"

                def _sync_git() -> None:
                    if (local_git / "HEAD").is_file():
                        if not (vol_git / "HEAD").is_file():
                            _rmtree_force(vol_git)
                            vol_git.parent.mkdir(parents=True, exist_ok=True)
                            subprocess.run(["git", "init", "--bare", str(vol_git)], check=True, capture_output=True)
                            subprocess.run(
                                ["git", "-C", str(vol_git), "symbolic-ref", "HEAD", "refs/heads/main"],
                                check=True,
                                capture_output=True,
                            )
                        subprocess.run(
                            ["git", "-C", str(local_git), "push", "--mirror", str(vol_git)],
                            check=True,
                            capture_output=True,
                        )
                    else:
                        shutil.copytree(
                            local_git,
                            vol_git,
                            dirs_exist_ok=True,
                            copy_function=_copy2_force,
                        )

                if git_lock is not None:
                    with git_lock:
                        _sync_git()
                else:
                    _sync_git()

            if (run_local / "events.jsonl").exists():
                run_vol.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_local / "events.jsonl", run_vol / "events.jsonl")
            world_private_vol.commit()

    def _make_eval_runner(self):
        from services.world import DocEvalOutcome

        def _run_eval(
            *,
            repo_tar: bytes,
            docs: list[dict[str, Any]],
            clauses: list[dict[str, str]],
            eval_id: str,
            eval_token: str,
            proxy_base_url: str,
            world_base_url: str,
            extra_env: dict[str, str],
        ) -> list[DocEvalOutcome]:
            fn = modal.Function.from_name(APP_NAME, "eval_doc_worker")
            call_args = [
                (
                    repo_tar,
                    d["pdf_rel_path"],
                    d["doc_id"],
                    clauses,
                    self._run_id,
                    proxy_base_url,
                    world_base_url,
                    eval_token,
                    extra_env,
                )
                for d in docs
            ]
            results: list[DocEvalOutcome] = []
            for doc, raw in zip(docs, fn.starmap(call_args, order_outputs=True, return_exceptions=True), strict=True):
                if isinstance(raw, BaseException):
                    results.append(
                        DocEvalOutcome(
                            doc_id=doc["doc_id"],
                            predictions={c["name"]: [] for c in clauses},
                            elapsed_s=0.0,
                            error=f"{type(raw).__name__}: {raw}",
                        )
                    )
                else:
                    results.append(
                        DocEvalOutcome(
                            doc_id=raw["doc_id"],
                            predictions=raw["predictions"],
                            elapsed_s=float(raw["elapsed_s"]),
                            error=str(raw.get("error", "")),
                        )
                    )
            return results

        return _run_eval

    def _make_train_runner(self):
        def _run_train(
            *,
            run_id: str,
            artifact_name: str,
            train_script: str,
            predict_script: str,
            use_gpu: bool,
        ) -> dict[str, Any]:
            fn_name = "run_training_gpu" if use_gpu else "run_training_cpu"
            fn = modal.Function.from_name(APP_NAME, fn_name)
            return fn.remote(run_id, artifact_name, train_script, predict_script)

        return _run_train

    def _make_pareto_notifier(self):
        import httpx

        def _notify(res: dict[str, Any]) -> None:
            cfg = self._msgboard_cfg or {}
            base_url = str(cfg.get("url") or "").rstrip("/")
            bot_token = str(cfg.get("bot_token") or "").strip()
            channel_id = cfg.get("channel_id")
            if not base_url or not bot_token or not channel_id:
                return
            worst = ", ".join(
                f"{w['clause']} ({w['combined_f1']:.2f})" for w in (res.get("worst_clauses") or [])[:3]
            )
            b = res.get("budget") or {}
            promo = " [promoted -> main]" if res.get("promoted_to_main") else ""
            headline = "NEW #1 DEV ACCURACY RECORD" if self._mode in ("accuracy", "no_llm_accuracy") else "NEW DEV PARETO WINNER"
            body = (
                f"{headline}: `{res['candidate_id']}` by **{res.get('agent', '?')}** "
                f"(parent `{res.get('parent_id', 'main')}`){promo}\n"
                f"- Metrics: `combined_f1={res['combined_f1']:.4f}` "
                f"(`pres={res['presence_f1']:.4f}`, `span={res['span_f1']:.4f}`, `hall={res['hallucination_rate']:.3f}`), "
                f"`${res['usd_per_1k_docs']:.2f}/1k docs`, `p95={res['p95_s']:.1f}s`\n"
                f"- Note: {res.get('note', '')}\n"
                f"- Hardest 3 clauses left: {worst}\n"
                f"- Budget remaining: `${b.get('remaining_usd', 0):.2f} / ${b.get('budget_cap_usd', 0):.2f}` "
                f"(Jev=`${b.get('jev_usd', 0):.3f}`, GPU=`${b.get('gpu_usd', 0):.3f}`) — "
                f"branch with `world.get_repo_bundle(ref=\"{res['candidate_id']}\")` or `parent_id=\"{res['candidate_id']}\"`."
            )
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                r = client.post(
                    f"{base_url}/v1/channels/{channel_id}/messages",
                    headers={
                        "Authorization": f"Bearer {bot_token}",
                        "Idempotency-Key": f"pareto-{res['candidate_id']}",
                    },
                    json={"body": body},
                )
                r.raise_for_status()

        return _notify

    def _make_world(self, run_id: str, budget_cap_usd: float, mode: str = "pareto", min_delta_f1: float = 0.0):
        from services.world import CuadOptWorld

        return CuadOptWorld(
            work_root=self.local_root,
            data_root=self.data_root,
            artifacts_root=self.artifacts_root,
            run_id=run_id,
            clauses=self.clauses,
            budget_cap_usd=budget_cap_usd,
            mode=mode,
            min_delta_f1=min_delta_f1,
            eval_runner=self._make_eval_runner(),
            train_runner=self._make_train_runner(),
            on_persist=self._persist_to_vol,
            on_pareto_win=self._make_pareto_notifier(),
        )

    def _build_world_asgi(self, world):
        from legion.world.server import create_app

        return create_app(world, token=self.world_token)

    @modal.exit()
    def shutdown(self) -> None:
        self._persist_to_vol()

    @modal.asgi_app()
    def web(self):
        return build_world_asgi(self, app_name=APP_NAME)
