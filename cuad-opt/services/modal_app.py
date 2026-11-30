"""Modal App (`cuad-opt-services`): CuadOptWorld + metered OpenRouter proxy + parallel eval workers + L4 GPU Docling & trainer.

Deploy from `cuad-opt/`:
    uv run modal deploy services/modal_app.py

Required Modal Secret (`cuad-opt-secrets`):
    OPENROUTER_API_KEY       - OpenRouter key used ONLY inside the metered proxy
    LEGION_WORLD_TOKEN       - shared secret for Legion World API v1
    LEGION_WORLD_ADMIN_TOKEN - admin secret for /_admin/* routes
"""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import modal

APP_NAME = "cuad-opt-services"
VOL_NAME = "cuad-opt-state"
SECRET_NAME = "cuad-opt-secrets"
L4_USD_PER_SECOND = 0.80 / 3600.0
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"
JEV_INPUT_USD_PER_TOKEN = 0.042 / 1_000_000.0  # $0.042 per 1M input tokens, $0 output
OPENROUTER_MIN_RESERVE_USD = 0.01
JEV_MIN_RESERVE_USD = 0.005
DOCLING_MIN_RESERVE_USD = 0.005
INFER_MIN_RESERVE_USD = 0.002

_ARTIFACT_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
_RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")


def _rmtree_force(path: Path) -> None:
    """Remove directory tree, clearing read-only attributes (e.g. git pack idx files on Windows)."""
    if not path.exists():
        return

    def _onexc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def _copy2_force(src: str | os.PathLike[str], dst: str | os.PathLike[str], *, follow_symlinks: bool = True) -> Any:
    """Copy file metadata+data, clearing read-only mode on an existing destination if needed."""
    dst_path = Path(dst)
    if dst_path.exists() and not dst_path.is_dir():
        os.chmod(dst_path, 0o700)
    return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


def validate_artifact_name(name: Any) -> str:
    """Validate artifact names so they cannot escape `/vol/artifacts/<run_id>/`."""
    if not isinstance(name, str) or not _ARTIFACT_NAME_RE.fullmatch(name):
        raise ValueError("artifact_name must match [A-Za-z0-9_-]+")
    return name


def validate_doc_rel_path(rel: Any, data_root: Path = Path("/vol/data")) -> str:
    """Validate that `doc_rel_path` is a clean relative path strictly inside `data_root`."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("doc_rel_path must be a non-empty relative path string")
    if "\x00" in rel or "\\" in rel:
        raise ValueError("doc_rel_path contains invalid characters")
    posix_path = PurePosixPath(rel)
    if rel.startswith("/") or posix_path.is_absolute() or PureWindowsPath(rel).drive:
        raise ValueError("doc_rel_path must be relative")
    if any(part in ("", ".", "..") for part in posix_path.parts):
        raise ValueError("doc_rel_path must not contain '..' or '.' segments")
    root_resolved = data_root.resolve()
    candidate = (root_resolved / posix_path).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise ValueError("doc_rel_path must stay within data_root")
    return posix_path.as_posix()


def validate_pages(pages: Any) -> list[int] | None:
    """Validate optional 1-indexed page list for Docling parsing."""
    if pages is None:
        return None
    if not isinstance(pages, list) or not pages:
        raise ValueError("pages must be a non-empty list of positive integers or null")
    for p in pages:
        if not isinstance(p, int) or isinstance(p, bool) or p < 1:
            raise ValueError("each page in pages must be an integer >= 1")
    return list(pages)


def estimate_openrouter_reservation(
    pricing_map: dict[str, tuple[float, float, float]],
    model_name: str,
    req_json: Any,
    raw_body: bytes,
) -> float:
    """Conservative pre-call USD reservation for a metered OpenRouter proxy request."""
    from services.world import fallback_openrouter_rates

    rates = pricing_map.get(model_name) or pricing_map.get((model_name or "").lower()) or fallback_openrouter_rates(model_name)
    in_rate, out_rate, _ = rates
    est_prompt_tokens = max(256, len(raw_body) // 2)
    est_completion_tokens = 4096
    if isinstance(req_json, dict):
        raw_max = req_json.get("max_completion_tokens")
        if not (isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0):
            raw_max = req_json.get("max_tokens")
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
            est_completion_tokens = min(raw_max, 131072)
    est = est_prompt_tokens * in_rate + est_completion_tokens * out_rate
    return max(OPENROUTER_MIN_RESERVE_USD, est)


def _extract_openrouter_usage(up: Any) -> tuple[dict[str, Any] | None, bool]:
    """Extract usage dict from JSON or SSE OpenRouter response; returns `(usage_dict, parsed_ok)`."""
    try:
        payload = up.json()
        if isinstance(payload, dict):
            usage = payload.get("usage")
            return (usage if isinstance(usage, dict) else {}), True
    except Exception:
        pass

    content_type = str((getattr(up, "headers", None) or {}).get("content-type", "")).lower()
    raw_text = getattr(up, "text", None)
    if raw_text is None:
        raw_bytes = getattr(up, "content", b"") or b""
        raw_text = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, bytes) else str(raw_bytes)
    if "text/event-stream" in content_type or "data:" in raw_text:
        found_usage: dict[str, Any] | None = None
        saw_data_json = False
        for line in raw_text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            if isinstance(chunk, dict):
                saw_data_json = True
                if isinstance(chunk.get("usage"), dict):
                    found_usage = chunk["usage"]
        if saw_data_json:
            return (found_usage or {}), True
    return None, False


class AsyncRWLock:
    """Async reader/writer lock lazily bound to the active event loop.

    Write-preferring by default (`writer_waiting` blocks new readers) so `/_admin/reset`
    does not starve. Re-entrant `eval_token` callbacks can pass `bypass_waiting=True`
    so in-flight `/tools/evaluate_candidate` or `/_admin/eval_split` requests waiting on
    `eval_doc_worker` callbacks never deadlock against a queued `/_admin/reset`.
    """

    def __init__(self) -> None:
        self._readers = 0
        self._writer_active = False
        self._writers_waiting = 0
        self._cond: asyncio.Condition | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _ensure_cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._loop is not loop:
            self._cond = asyncio.Condition()
            self._loop = loop
        return self._cond

    @asynccontextmanager
    async def reader(self, *, bypass_waiting: bool = False):
        cond = self._ensure_cond()
        async with cond:
            while self._writer_active or (not bypass_waiting and self._writers_waiting > 0):
                await cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            async with cond:
                self._readers -= 1
                if self._readers == 0:
                    cond.notify_all()

    @asynccontextmanager
    async def writer(self):
        cond = self._ensure_cond()
        async with cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    await cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
                if self._writers_waiting == 0 and not self._writer_active:
                    cond.notify_all()
        try:
            yield
        finally:
            async with cond:
                self._writer_active = False
                cond.notify_all()

app = modal.App(APP_NAME)
state_vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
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
else:
    world_image = _base_world_image
    eval_image = _base_eval_image

docling_image = _base_docling_image
gpu_ml_image = _base_gpu_ml_image


# --------------------------------------------------------------------------- 1. Parallel Doc Eval Worker
@app.function(
    image=eval_image,
    cpu=2.0,
    memory=2048,
    max_containers=10,
    volumes={"/vol": state_vol},
    timeout=300,
    scaledown_window=180,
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
) -> dict[str, Any]:
    """Run candidate `cuad_pipeline.extract()` on one CUAD PDF inside an isolated container."""
    import httpx

    state_vol.reload()
    t0 = time.monotonic()
    # Isolate per-eval env overrides so warm Modal containers never leak CUAD_BASELINE_MODEL across candidates.
    managed_keys = {"CUAD_BASELINE_MODEL", "CUAD_MODEL", *(str(k) for k in (extra_env or {}))}
    saved_env = {k: os.environ.get(k) for k in managed_keys}
    for k in ("CUAD_BASELINE_MODEL", "CUAD_MODEL"):
        os.environ.pop(k, None)
    for k, v in (extra_env or {}).items():
        os.environ[str(k)] = str(v)

    try:
        with tempfile.TemporaryDirectory(prefix="cuad-eval-") as tmp:
            cand_dir = Path(tmp) / "pipeline"
            cand_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(repo_tar), mode="r:gz") as tar:
                tar.extractall(path=cand_dir, filter="data")

            if str(cand_dir) not in sys.path:
                sys.path.insert(0, str(cand_dir))

            # Evict any cached cuad_pipeline modules between calls on a warm container.
            for mod_name in [m for m in list(sys.modules) if m == "cuad_pipeline" or m.startswith("cuad_pipeline.")]:
                del sys.modules[mod_name]

            try:
                from cuad_pipeline.contract import ClauseSpec, RuntimeContext
                from cuad_pipeline.extract import extract

                def _call_docling(pdf_path: Path, pages: list[int] | None = None) -> dict[str, Any]:
                    if not world_base_url:
                        raise RuntimeError("world_base_url unavailable for metered Docling call")
                    rel = str(pdf_path.resolve().relative_to(Path("/vol/data").resolve()))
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
                artifacts_dir = Path("/vol/artifacts") / run_id
                ctx = RuntimeContext(
                    openai_base_url=proxy_base_url,
                    openai_api_key=eval_token,
                    doc_id=doc_id,
                    artifacts_dir=artifacts_dir if artifacts_dir.exists() else None,
                    _docling_fn=_call_docling,
                    _infer_fn=_call_infer,
                    _jev_fn=_call_jev,
                )
                pdf_path = Path("/vol/data") / doc_rel_path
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
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# --------------------------------------------------------------------------- 2. Metered Modal L4 Docling Parser
@app.function(
    image=docling_image,
    gpu="L4",
    volumes={"/vol": state_vol},
    timeout=300,
    scaledown_window=180,
)
def parse_pdf_docling_gpu(doc_rel_path: str, pages: list[int] | None = None) -> dict[str, Any]:
    """Parse a CUAD PDF (or specific 1-indexed pages) on L4 GPU via Docling."""
    clean_rel = validate_doc_rel_path(doc_rel_path, Path("/vol/data"))
    clean_pages = validate_pages(pages)

    import fitz
    from docling.document_converter import DocumentConverter

    t0 = time.monotonic()
    state_vol.reload()
    src_path = Path("/vol/data") / clean_rel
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

        converter = DocumentConverter()
        conv = converter.convert(str(target))
        markdown = conv.document.export_to_markdown()

    elapsed_s = time.monotonic() - t0
    state_vol.commit()
    return {
        "markdown": markdown,
        "page_count": total_pages,
        "parsed_pages": parsed_pages,
        "elapsed_s": round(elapsed_s, 3),
    }


# --------------------------------------------------------------------------- 3. Metered Modal L4 Trainer & Artifact Inference
def _run_training_impl(run_id: str, artifact_name: str, train_script: str, predict_script: str) -> dict[str, Any]:
    state_vol.reload()
    t0 = time.monotonic()
    art_dir = Path("/vol/artifacts") / run_id / artifact_name
    art_dir.mkdir(parents=True, exist_ok=True)

    train_file = art_dir / "train.py"
    train_file.write_text(train_script, encoding="utf-8")
    if predict_script.strip():
        (art_dir / "predict.py").write_text(predict_script, encoding="utf-8")

    env = dict(os.environ)
    env["CUAD_DATA_DIR"] = "/vol/data"
    env["CUAD_TRAIN_MANIFEST"] = "/vol/data/train_manifest.json"
    env["CUAD_ARTIFACT_DIR"] = str(art_dir)

    proc = subprocess.run(
        [sys.executable, str(train_file)],
        cwd=str(art_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_s = time.monotonic() - t0
    state_vol.commit()
    combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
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
    volumes={"/vol": state_vol},
    timeout=900,
    scaledown_window=180,
)
def run_training_gpu(run_id: str, artifact_name: str, train_script: str, predict_script: str = "") -> dict[str, Any]:
    return _run_training_impl(run_id, artifact_name, train_script, predict_script)


@app.function(
    image=eval_image,
    cpu=4.0,
    memory=4096,
    volumes={"/vol": state_vol},
    timeout=600,
    scaledown_window=120,
)
def run_training_cpu(run_id: str, artifact_name: str, train_script: str, predict_script: str = "") -> dict[str, Any]:
    return _run_training_impl(run_id, artifact_name, train_script, predict_script)


@app.function(
    image=gpu_ml_image,
    gpu="L4",
    volumes={"/vol": state_vol},
    timeout=120,
    scaledown_window=120,
)
def infer_artifact_gpu(run_id: str, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Run `/vol/artifacts/<run_id>/<artifact_name>/predict.py:predict(artifact_dir, payload)` on L4 GPU."""
    import importlib.util

    clean_name = validate_artifact_name(artifact_name)
    state_vol.reload()
    t0 = time.monotonic()
    run_root = (Path("/vol/artifacts") / run_id).resolve()
    art_dir = (run_root / clean_name).resolve()
    if not art_dir.is_relative_to(run_root):
        raise ValueError("artifact_name escaped artifacts directory")
    predict_path = art_dir / "predict.py"
    if not predict_path.is_file():
        raise FileNotFoundError(f"predict.py not found in artifact {clean_name!r}")

    spec = importlib.util.spec_from_file_location(f"cuad_art_{clean_name}", str(predict_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {predict_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result = mod.predict(art_dir, payload)
    elapsed_s = time.monotonic() - t0
    return {"result": result, "elapsed_s": round(elapsed_s, 3)}


# --------------------------------------------------------------------------- 4. WorldService (World API + Metered Proxy + Admin)
def _sqlite_backup(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".db.tmp")
    sconn = sqlite3.connect(str(src))
    dconn = sqlite3.connect(str(tmp))
    try:
        sconn.backup(dconn)
    finally:
        dconn.close()
        sconn.close()
    os.replace(tmp, dst)


def _load_openrouter_pricing() -> dict[str, tuple[float, float, float]]:
    """Fetch OpenRouter list pricing map: model_id -> (prompt, completion, cache_read) USD/token."""
    import httpx

    pricing: dict[str, tuple[float, float, float]] = {}
    try:
        r = httpx.get(f"{OPENROUTER_BASE}/models", timeout=15.0)
        r.raise_for_status()
        for m in r.json().get("data") or []:
            mid = str(m.get("id") or "").strip()
            p = m.get("pricing") or {}
            if not mid:
                continue
            try:
                in_r = max(0.0, float(p.get("prompt") or 0.0))
                out_r = max(0.0, float(p.get("completion") or 0.0))
                raw_cache = p.get("input_cache_read")
                cache_r = max(0.0, float(raw_cache)) if raw_cache is not None else in_r * 0.25
            except (TypeError, ValueError):
                continue
            pricing[mid] = (in_r, out_r, cache_r)
            pricing[mid.lower()] = (in_r, out_r, cache_r)
    except Exception as exc:
        print(f"[cuad-world] OpenRouter model catalog pricing fetch failed (using fallback rates): {exc}", flush=True)
    return pricing


@app.cls(
    image=world_image,
    cpu=2.0,
    memory=2048,
    max_containers=1,
    scaledown_window=300,
    volumes={"/vol": state_vol},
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
        self.vol_root = Path("/vol/world")
        self.local_root = Path("/tmp/cuad-world")
        self.data_root = Path("/vol/data")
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
        state_vol.reload()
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
        state_vol.reload()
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
            if (run_local / "world.db").exists():
                _sqlite_backup(run_local / "world.db", run_vol / "world.db")
            if (run_local / "pipeline.git").exists():
                shutil.copytree(
                    run_local / "pipeline.git",
                    run_vol / "pipeline.git",
                    dirs_exist_ok=True,
                    copy_function=_copy2_force,
                )
            if (run_local / "events.jsonl").exists():
                run_vol.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_local / "events.jsonl", run_vol / "events.jsonl")
            state_vol.commit()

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
            for raw in fn.starmap(call_args, order_outputs=True):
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
        return build_world_asgi(self)


def build_world_asgi(
    service: Any,
    *,
    docling_fn: Any = None,
    infer_fn: Any = None,
    http_client_factory: Any = None,
):
    import httpx
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response

    from services.world import BudgetExceededError, compute_cold_openrouter_cost

    if http_client_factory is None:
        http_client_factory = httpx.AsyncClient

    rwlock = getattr(service, "_rwlock", None)
    if rwlock is None:
        rwlock = AsyncRWLock()
        service._rwlock = rwlock

    def _check_admin(request: Request) -> bool:
        got = request.headers.get("x-world-token", "").strip()
        return bool(service.admin_token) and hmac.compare_digest(got, service.admin_token)

    def _capture_public_url(request: Request, world: Any) -> None:
        proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
        host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
        if host and world is not None:
            world.set_public_base_url(f"{proto}://{host}")

    def _resolve_eval_auth(request: Request, world: Any) -> str | None:
        tok = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not tok or world is None:
            return None
        return world.resolve_eval_token(tok)

    def _has_active_eval_token(scope: dict[str, Any]) -> bool:
        headers = dict(scope.get("headers") or [])
        auth_val = headers.get(b"authorization", b"").decode("latin-1")
        tok = auth_val.removeprefix("Bearer ").strip()
        world = getattr(service, "_world", None)
        return bool(tok and world is not None and world.resolve_eval_token(tok))

    async def asgi(scope, receive, send):
        if scope["type"] == "lifespan":
            async with rwlock.reader():
                inner = service._inner
            await inner(scope, receive, send)
            return

        if scope["type"] != "http":
            async with rwlock.reader():
                inner = service._inner
                await inner(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET")

        # 4. Admin: Reset & Seed Run (/_admin/reset) — exclusive writer lock
        if path == "/_admin/reset" and method == "POST":
            request = Request(scope, receive)
            if not _check_admin(request):
                await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
            run_id = request.query_params.get("run_id", "").strip() or f"cuad-{int(time.time())}"
            if not _RUN_ID_RE.fullmatch(run_id) or run_id in (".", ".."):
                await JSONResponse({"ok": False, "error": "invalid run_id"}, status_code=400)(scope, receive, send)
                return
            try:
                budget_cap = float(request.query_params.get("budget_cap_usd", "5.0"))
                min_delta_f1 = max(0.0, float(request.query_params.get("min_delta_f1", "0.0")))
            except ValueError:
                await JSONResponse({"ok": False, "error": "invalid numeric query parameter"}, status_code=400)(
                    scope, receive, send
                )
                return
            mode = request.query_params.get("mode", "pareto").strip() or "pareto"
            bundle_bytes = await request.body()
            if not bundle_bytes:
                await JSONResponse({"ok": False, "error": "empty git bundle body"}, status_code=400)(
                    scope, receive, send
                )
                return
            mb_url = request.headers.get("x-msgboard-url", "").strip()
            mb_bot = request.headers.get("x-msgboard-bot-token", "").strip()
            mb_ch = request.headers.get("x-msgboard-channel-id", "").strip()
            msgboard_cfg = (
                {"url": mb_url, "bot_token": mb_bot, "channel_id": int(mb_ch)}
                if mb_url and mb_bot and mb_ch.isdigit()
                else {}
            )

            def _do_reset() -> str:
                service._persist_to_vol()
                local_dir = service.local_root / "runs" / run_id
                vol_dir = service.vol_root / "runs" / run_id
                with tempfile.TemporaryDirectory(prefix="cuad-reset-backup-") as backup_tmp:
                    backup_local = Path(backup_tmp) / "local_run"
                    had_local = local_dir.exists()
                    if had_local:
                        shutil.copytree(
                            local_dir,
                            backup_local,
                            dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("world.db", "world.db-wal", "world.db-shm"),
                        )
                        if (local_dir / "world.db").exists():
                            _sqlite_backup(local_dir / "world.db", backup_local / "world.db")
                    try:
                        _rmtree_force(local_dir)
                        new_world = service._make_world(run_id, budget_cap, mode, min_delta_f1)
                        _capture_public_url(request, new_world)
                        head_sha = new_world.seed_from_bundle_bytes(bundle_bytes)
                        new_inner = service._build_world_asgi(new_world)
                    except Exception:
                        _rmtree_force(local_dir)
                        if had_local and backup_local.exists():
                            shutil.copytree(backup_local, local_dir, dirs_exist_ok=True)
                        raise

                    _rmtree_force(vol_dir)
                    service._write_active_meta(run_id, budget_cap, msgboard_cfg, mode, min_delta_f1)
                    service._run_id = run_id
                    service._budget_cap_usd = budget_cap
                    service._mode = mode
                    service._min_delta_f1 = min_delta_f1
                    service._msgboard_cfg = msgboard_cfg
                    service._world = new_world
                    service._inner = new_inner
                    service._persist_to_vol()
                    return head_sha

            async with rwlock.writer():
                head_sha = await asyncio.to_thread(_do_reset)

            await JSONResponse(
                {
                    "ok": True,
                    "run_id": run_id,
                    "head_sha": head_sha,
                    "budget_cap_usd": budget_cap,
                    "mode": mode,
                    "min_delta_f1": min_delta_f1,
                }
            )(scope, receive, send)
            return

        # Allow callbacks from active eval_doc_worker runs to bypass queued resets so they cannot deadlock.
        bypass_waiting = (path.startswith("/proxy/") or path.startswith("/_gpu/")) and _has_active_eval_token(scope)

        async with rwlock.reader(bypass_waiting=bypass_waiting):
            world = service._world
            inner = service._inner

            # Always remember our own public URL from incoming requests so eval workers can call back.
            if path.startswith("/tools/") or path.startswith("/_admin/"):
                headers = dict(scope.get("headers") or [])
                host_b = headers.get(b"x-forwarded-host") or headers.get(b"host")
                proto_b = headers.get(b"x-forwarded-proto") or b"https"
                if host_b and world is not None:
                    world.set_public_base_url(f"{proto_b.decode()}://{host_b.decode()}")

            # 1a. Metered TypeSafe AI Jev Proxy (/proxy/typesafe/v1/systemone)
            if path == "/proxy/typesafe/v1/systemone" and method == "POST":
                request = Request(scope, receive)
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"error": {"message": "unauthorized proxy token"}}, status_code=401)(
                        scope, receive, send
                    )
                    return
                if not service.typesafe_key:
                    await JSONResponse(
                        {"error": {"message": "TYPESAFE_API_KEY not configured on WorldService"}}, status_code=503
                    )(scope, receive, send)
                    return
                raw_body = await request.body()
                model_name = "jev-latest"
                try:
                    req_json = json.loads(raw_body) if raw_body else {}
                    if isinstance(req_json, dict):
                        model_name = str(req_json.get("model") or "jev-latest")
                except Exception:
                    pass
                est_tokens = max(1000, len(raw_body) // 2)
                est_jev_cost = max(JEV_MIN_RESERVE_USD, est_tokens * JEV_INPUT_USD_PER_TOKEN)
                try:
                    res_id = world.reserve_budget(est_jev_cost)
                except BudgetExceededError as exc:
                    await JSONResponse({"error": {"message": str(exc), "code": "budget_exceeded"}}, status_code=402)(
                        scope, receive, send
                    )
                    return

                try:
                    up_headers = {
                        "Authorization": f"Bearer {service.typesafe_key}",
                        "Content-Type": "application/json",
                    }
                    if request.headers.get("typesafe-danger-zone-long-context"):
                        up_headers["TypeSafe-Danger-Zone-Long-Context"] = request.headers[
                            "typesafe-danger-zone-long-context"
                        ]
                    doc_id = request.headers.get("x-cuad-doc-id", "")
                    t0 = time.monotonic()
                    async with http_client_factory(timeout=120.0) as client:
                        up = await client.post(TYPESAFE_SYSTEMONE_URL, headers=up_headers, content=raw_body)
                    if up.status_code >= 400:
                        print(f"[cuad-world] TypeSafe upstream {up.status_code}: {up.text[:240]}", flush=True)
                    latency_ms = (time.monotonic() - t0) * 1000.0
                    in_toks = 0
                    out_toks = 0
                    parsed_ok = False
                    try:
                        payload = up.json()
                        if isinstance(payload, dict):
                            parsed_ok = True
                            usage = payload.get("usage") or {}
                            in_toks = int(usage.get("input_tokens") or 0)
                            out_toks = int(usage.get("output_tokens") or 0)
                    except Exception:
                        pass
                    if not parsed_ok and up.status_code < 400:
                        await JSONResponse(
                            {
                                "error": {
                                    "code": "invalid_upstream_response",
                                    "message": "Upstream returned non-JSON response",
                                }
                            },
                            status_code=502,
                        )(scope, receive, send)
                        return
                    jev_cost = in_toks * JEV_INPUT_USD_PER_TOKEN
                    if jev_cost > 0 or in_toks > 0:
                        world.settle_spend(
                            res_id,
                            eval_id=eval_id,
                            doc_id=doc_id,
                            kind="jev",
                            model=model_name,
                            cost_usd=jev_cost,
                            cold_cost_usd=jev_cost,
                            prompt_tokens=in_toks,
                            completion_tokens=out_toks,
                            latency_ms=latency_ms,
                        )
                        res_id = None
                    await Response(
                        content=up.content,
                        status_code=up.status_code,
                        media_type=up.headers.get("content-type", "application/json"),
                    )(scope, receive, send)
                    return
                finally:
                    world.release_budget(res_id)

            # 1b. Metered OpenRouter Proxy (/proxy/v1/chat/completions, /proxy/v1/embeddings, etc.)
            if path.startswith("/proxy/v1/"):
                request = Request(scope, receive)
                cur_mode = world.mode if world is not None else getattr(service, "_mode", "pareto")
                if cur_mode in ("accuracy", "no_llm_accuracy"):
                    await JSONResponse(
                        {
                            "error": {
                                "code": "endpoint_unavailable",
                                "message": "OpenRouter proxy is not enabled for this run. Use ctx.jev_query(), trained GPU/CPU models, Docling, or local NLP.",
                            }
                        },
                        status_code=403,
                    )(scope, receive, send)
                    return
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"error": {"message": "unauthorized proxy token"}}, status_code=401)(
                        scope, receive, send
                    )
                    return

                upstream_sub = path.removeprefix("/proxy/v1/")
                raw_body = await request.body()
                model_name = ""
                req_json: Any = {}
                if raw_body:
                    try:
                        req_json = json.loads(raw_body)
                    except Exception:
                        if method == "POST":
                            await JSONResponse(
                                {"error": {"code": "invalid_json", "message": "request body must be valid JSON"}},
                                status_code=400,
                            )(scope, receive, send)
                            return
                        req_json = {}
                if isinstance(req_json, dict):
                    if req_json.get("stream"):
                        await JSONResponse(
                            {
                                "error": {
                                    "code": "streaming_unsupported",
                                    "message": "Streaming is not supported by the metered proxy",
                                }
                            },
                            status_code=400,
                        )(scope, receive, send)
                        return
                    model_name = str(req_json.get("model", ""))
                    if upstream_sub == "chat/completions":
                        req_json.setdefault("usage", {"include": True})
                        raw_body = json.dumps(req_json).encode("utf-8")

                est_cost = estimate_openrouter_reservation(service._model_pricing, model_name, req_json, raw_body)
                try:
                    res_id = world.reserve_budget(est_cost)
                except BudgetExceededError as exc:
                    await JSONResponse({"error": {"message": str(exc), "code": "budget_exceeded"}}, status_code=402)(
                        scope, receive, send
                    )
                    return

                try:
                    doc_id = request.headers.get("x-cuad-doc-id", "")
                    t0 = time.monotonic()
                    async with http_client_factory(timeout=180.0) as client:
                        up = await client.request(
                            method=method,
                            url=f"{OPENROUTER_BASE}/{upstream_sub}",
                            headers={
                                "Authorization": f"Bearer {service.openrouter_key}",
                                "Content-Type": "application/json",
                                "HTTP-Referer": "https://github.com/Sawyer-Middeleer/cuad-opt",
                                "X-Title": "cuad-opt",
                            },
                            content=raw_body,
                        )
                    latency_ms = (time.monotonic() - t0) * 1000.0
                    prompt_tokens = 0
                    completion_tokens = 0
                    cached_tokens = 0
                    cost_usd = 0.0
                    cold_cost_usd = 0.0
                    usage, parsed_ok = _extract_openrouter_usage(up)
                    if not parsed_ok and up.status_code < 400 and up.status_code != 204 and method != "HEAD":
                        await JSONResponse(
                            {
                                "error": {
                                    "code": "invalid_upstream_response",
                                    "message": "Upstream returned non-JSON response",
                                }
                            },
                            status_code=502,
                        )(scope, receive, send)
                        return
                    if usage:
                        try:
                            prompt_tokens = int(usage.get("prompt_tokens") or 0)
                            completion_tokens = int(usage.get("completion_tokens") or 0)
                            pt_details = usage.get("prompt_tokens_details") or {}
                            cached_tokens = int(pt_details.get("cached_tokens") or 0)
                            doc_call_idx = world.next_doc_call_index(eval_id, doc_id)
                            cold_cost_usd = compute_cold_openrouter_cost(
                                service._model_pricing,
                                model_name,
                                prompt_tokens,
                                completion_tokens,
                                cached_tokens=cached_tokens,
                                doc_call_index=doc_call_idx,
                            )
                            if usage.get("cost") is not None:
                                cost_usd = float(usage["cost"])
                            elif prompt_tokens or completion_tokens:
                                cost_usd = cold_cost_usd
                        except Exception:
                            pass

                    if cost_usd > 0 or cold_cost_usd > 0 or prompt_tokens > 0:
                        world.settle_spend(
                            res_id,
                            eval_id=eval_id,
                            doc_id=doc_id,
                            kind="openrouter",
                            model=model_name,
                            cost_usd=cost_usd,
                            cold_cost_usd=cold_cost_usd,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            cached_tokens=cached_tokens,
                            latency_ms=latency_ms,
                        )
                        res_id = None
                    await Response(
                        content=up.content,
                        status_code=up.status_code,
                        media_type=up.headers.get("content-type", "application/json"),
                    )(scope, receive, send)
                    return
                finally:
                    world.release_budget(res_id)

            # 2. Metered GPU Docling Callback (/_gpu/docling)
            if path == "/_gpu/docling" and method == "POST":
                request = Request(scope, receive)
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                if not isinstance(body, dict):
                    await JSONResponse({"ok": False, "error": "request body must be a JSON object"}, status_code=400)(
                        scope, receive, send
                    )
                    return
                try:
                    clean_rel = validate_doc_rel_path(body.get("doc_rel_path"), Path("/vol/data"))
                except ValueError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=400)(scope, receive, send)
                    return
                try:
                    pages = validate_pages(body.get("pages"))
                except ValueError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=400)(scope, receive, send)
                    return
                est_docling = max(DOCLING_MIN_RESERVE_USD, 0.002 * len(pages)) if pages else DOCLING_MIN_RESERVE_USD
                try:
                    res_id = world.reserve_budget(est_docling)
                except BudgetExceededError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=402)(scope, receive, send)
                    return

                try:
                    if docling_fn is not None:
                        res = await docling_fn(clean_rel, pages)
                    else:
                        fn = modal.Function.from_name(APP_NAME, "parse_pdf_docling_gpu")
                        res = await fn.remote.aio(clean_rel, pages)
                    elapsed_s = float(res.get("elapsed_s", 0.0))
                    world.settle_spend(
                        res_id,
                        eval_id=eval_id,
                        doc_id=str(body.get("doc_id", "")),
                        kind="gpu_docling",
                        model="docling-l4",
                        cost_usd=elapsed_s * L4_USD_PER_SECOND,
                        gpu_seconds=elapsed_s,
                        latency_ms=elapsed_s * 1000.0,
                    )
                    res_id = None
                    await JSONResponse(res)(scope, receive, send)
                    return
                finally:
                    world.release_budget(res_id)

            # 3. Metered GPU Artifact Inference Callback (/_gpu/infer)
            if path == "/_gpu/infer" and method == "POST":
                request = Request(scope, receive)
                eval_id = _resolve_eval_auth(request, world)
                if not eval_id:
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                if not isinstance(body, dict):
                    await JSONResponse({"ok": False, "error": "request body must be a JSON object"}, status_code=400)(
                        scope, receive, send
                    )
                    return
                try:
                    clean_artifact = validate_artifact_name(body.get("artifact_name"))
                except ValueError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=400)(scope, receive, send)
                    return
                payload = body.get("payload")
                if payload is None:
                    payload = {}
                elif not isinstance(payload, dict):
                    await JSONResponse({"ok": False, "error": "payload must be a JSON object"}, status_code=400)(
                        scope, receive, send
                    )
                    return
                payload_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
                est_infer = max(INFER_MIN_RESERVE_USD, INFER_MIN_RESERVE_USD + (payload_bytes // 100_000) * 0.001)
                try:
                    res_id = world.reserve_budget(est_infer)
                except BudgetExceededError as exc:
                    await JSONResponse({"ok": False, "error": str(exc)}, status_code=402)(scope, receive, send)
                    return

                try:
                    if infer_fn is not None:
                        res = await infer_fn(service._run_id, clean_artifact, payload)
                    else:
                        fn = modal.Function.from_name(APP_NAME, "infer_artifact_gpu")
                        res = await fn.remote.aio(service._run_id, clean_artifact, payload)
                    elapsed_s = float(res.get("elapsed_s", 0.0))
                    world.settle_spend(
                        res_id,
                        eval_id=eval_id,
                        doc_id=str(body.get("doc_id", "")),
                        kind="gpu_infer",
                        model=f"artifact:{clean_artifact}",
                        cost_usd=elapsed_s * L4_USD_PER_SECOND,
                        gpu_seconds=elapsed_s,
                        latency_ms=elapsed_s * 1000.0,
                    )
                    res_id = None
                    await JSONResponse(res)(scope, receive, send)
                    return
                finally:
                    world.release_budget(res_id)

            # 4b. Admin: Configure live Msgboard world-bot notifications (/_admin/msgboard)
            if path == "/_admin/msgboard" and method == "POST":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                service._msgboard_cfg = {
                    "url": str(body["url"]).rstrip("/"),
                    "bot_token": str(body["bot_token"]).strip(),
                    "channel_id": int(body["channel_id"]),
                }
                service._write_active_meta(service._run_id, service._budget_cap_usd, service._msgboard_cfg)
                service._persist_to_vol()
                await JSONResponse(
                    {
                        "ok": True,
                        "msgboard": {
                            "url": service._msgboard_cfg["url"],
                            "channel_id": service._msgboard_cfg["channel_id"],
                        },
                    }
                )(scope, receive, send)
                return

            # 5. Admin: Direct Split Evaluation (used by run_baseline.py & eval_test.py)
            if path == "/_admin/eval_split" and method == "POST":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return
                _capture_public_url(request, world)
                try:
                    body = await request.json()
                except Exception:
                    await JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)(scope, receive, send)
                    return
                if body.get("bump_budget_usd"):
                    bump = float(body["bump_budget_usd"])
                    with world._lock:
                        new_cap = round(max(service._budget_cap_usd, world.budget_summary()["spent_usd"]) + bump, 4)
                        service._budget_cap_usd = new_cap
                        world.budget_cap_usd = new_cap
                    service._write_active_meta(service._run_id, service._budget_cap_usd)

                res = await asyncio.to_thread(
                    world.evaluate_internal,
                    patch=str(body.get("patch", "")),
                    split=str(body.get("split", "dev")),
                    parent_id=str(body.get("parent_id", "main")),
                    agent_name=str(body.get("agent_name", "operator")),
                    note=str(body.get("note", "admin eval")),
                    promote_if_pareto=bool(body.get("promote_if_pareto", False)),
                    extra_env=dict(body.get("extra_env") or {}),
                    explicit_id=body.get("candidate_id"),
                )
                await JSONResponse({"ok": True, "result": res})(scope, receive, send)
                return

            # 6a. Admin: Fast Read-Only State Snapshot for Live Dashboard (/_admin/state)
            if path == "/_admin/state" and method == "GET":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return

                state_obj = await asyncio.to_thread(world.export_state)
                await JSONResponse(state_obj)(scope, receive, send)
                return

            # 6b. Admin: Export Artifacts (/_admin/export)
            if path == "/_admin/export" and method == "GET":
                request = Request(scope, receive)
                if not _check_admin(request):
                    await JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)(scope, receive, send)
                    return

                def _build_export_tar() -> bytes:
                    service._persist_to_vol()
                    buf = io.BytesIO()
                    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                        if world.bare_repo.exists():
                            with tempfile.TemporaryDirectory(prefix="cuad-export-") as tmpdir:
                                bundle_path = Path(tmpdir) / "pipeline.bundle"
                                subprocess.run(
                                    ["git", "-C", str(world.bare_repo), "bundle", "create", str(bundle_path), "--all"],
                                    check=True,
                                    capture_output=True,
                                )
                                tar.add(str(bundle_path), arcname="pipeline.bundle")
                        if world.events_path.exists():
                            tar.add(str(world.events_path), arcname="events.jsonl")
                        exported = json.dumps(world.export_state(), indent=2).encode("utf-8")
                        info = tarfile.TarInfo(name="export.json")
                        info.size = len(exported)
                        tar.addfile(info, io.BytesIO(exported))
                    return buf.getvalue()

                payload = await asyncio.to_thread(_build_export_tar)
                await Response(content=payload, media_type="application/gzip")(scope, receive, send)
                return

            await inner(scope, receive, send)

    return asgi
