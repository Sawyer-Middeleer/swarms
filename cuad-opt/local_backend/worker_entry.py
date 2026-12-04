"""Container-side entrypoint executed via `docker exec -i` inside local eval/GPU workers.

Commands (each reads a single JSON object from stdin and writes one JSON object to stdout):
  - `eval`    : Run candidate `cuad_pipeline.extract()` on one CUAD PDF.
  - `train`   : Run an agent's `train.py` script against `/vol/train_data` -> `/vol/artifacts/<run_id>/<name>`.
  - `docling` : Parse a CUAD PDF (or selected 1-indexed pages) via Docling.
  - `infer`   : Run `/vol/artifacts/<run_id>/<name>/predict.py:predict(art_dir, payload)`.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any

_ARTIFACT_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
_CONVERTER: Any = None


def _validate_artifact_name(name: Any) -> str:
    if not isinstance(name, str) or not _ARTIFACT_NAME_RE.fullmatch(name):
        raise ValueError("artifact_name must match [A-Za-z0-9_-]+")
    return name


def _validate_doc_rel_path(rel: Any, vol_root: Path = Path("/vol")) -> str:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("doc_rel_path must be a non-empty relative path string")
    if "\x00" in rel or "\\" in rel:
        raise ValueError("doc_rel_path contains invalid characters")
    posix_path = PurePosixPath(rel)
    if rel.startswith("/") or posix_path.is_absolute():
        raise ValueError("doc_rel_path must be relative")
    if any(part in ("", ".", "..") for part in posix_path.parts):
        raise ValueError("doc_rel_path must not contain '..' or '.' segments")
    root_resolved = vol_root.resolve()
    candidate = (root_resolved / posix_path).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise ValueError("doc_rel_path must stay within /vol")
    return posix_path.as_posix()


def _validate_pages(pages: Any) -> list[int] | None:
    if pages is None:
        return None
    if not isinstance(pages, list) or not pages:
        raise ValueError("pages must be a non-empty list of positive integers or null")
    for p in pages:
        if not isinstance(p, int) or isinstance(p, bool) or p < 1:
            raise ValueError("each page in pages must be an integer >= 1")
    return list(pages)


def _cmd_eval(req: dict[str, Any]) -> dict[str, Any]:
    import httpx

    repo_tar = base64.b64decode(req["repo_tar_b64"])
    doc_rel_path = str(req["doc_rel_path"])
    doc_id = str(req["doc_id"])
    clauses_dicts = list(req["clauses_dicts"])
    run_id = str(req["run_id"])
    proxy_base_url = str(req.get("proxy_base_url") or "")
    world_base_url = str(req.get("world_base_url") or "")
    eval_token = str(req.get("eval_token") or "")
    extra_env = dict(req.get("extra_env") or {})
    vol_root = Path(req.get("vol_root") or "/vol")

    t0 = time.monotonic()
    managed_keys = {"CUAD_BASELINE_MODEL", "CUAD_MODEL", *(str(k) for k in extra_env)}
    saved_env = {k: os.environ.get(k) for k in managed_keys}
    for k in ("CUAD_BASELINE_MODEL", "CUAD_MODEL"):
        os.environ.pop(k, None)
    for k, v in extra_env.items():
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


def _cmd_train(req: dict[str, Any]) -> dict[str, Any]:
    run_id = str(req["run_id"])
    artifact_name = _validate_artifact_name(req["artifact_name"])
    train_script = str(req["train_script"])
    predict_script = str(req.get("predict_script") or "")
    artifacts_root = Path(req.get("artifacts_root") or "/vol/artifacts")
    train_data_root = Path(req.get("train_data_root") or "/vol/train_data")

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
        shutil.rmtree(art_dir, ignore_errors=True)
        raise

    elapsed_s = time.monotonic() - t0
    combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        shutil.rmtree(art_dir, ignore_errors=True)
        return {
            "exit_code": proc.returncode,
            "elapsed_s": round(elapsed_s, 3),
            "stdout_tail": combined_out[-4000:],
            "files": [],
        }

    files = sorted(p.relative_to(art_dir).as_posix() for p in art_dir.rglob("*") if p.is_file())
    return {
        "exit_code": proc.returncode,
        "elapsed_s": round(elapsed_s, 3),
        "stdout_tail": combined_out[-4000:],
        "files": files,
    }


def _cmd_docling(req: dict[str, Any]) -> dict[str, Any]:
    global _CONVERTER
    import pymupdf as fitz

    vol_root = Path(req.get("vol_root") or "/vol")
    clean_rel = _validate_doc_rel_path(req.get("doc_rel_path"), vol_root)
    parts = PurePosixPath(clean_rel).parts
    if len(parts) < 2 or parts[0] != "pdfs":
        raise ValueError("doc_rel_path must stay within pdfs/")
    clean_pages = _validate_pages(req.get("pages"))

    t0 = time.monotonic()
    src_path = vol_root / clean_rel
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

        if _CONVERTER is None:
            from docling.document_converter import DocumentConverter

            _CONVERTER = DocumentConverter()
        conv = _CONVERTER.convert(str(target))
        markdown = conv.document.export_to_markdown()

    return {
        "markdown": markdown,
        "page_count": total_pages,
        "parsed_pages": parsed_pages,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _cmd_infer(req: dict[str, Any]) -> dict[str, Any]:
    run_id = str(req["run_id"])
    clean_name = _validate_artifact_name(req["artifact_name"])
    payload = req.get("payload") or {}
    artifacts_root = Path(req.get("artifacts_root") or "/vol/artifacts")

    t0 = time.monotonic()
    run_root = (artifacts_root / run_id).resolve()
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
    return {"result": result, "elapsed_s": round(time.monotonic() - t0, 3)}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in ("eval", "train", "docling", "infer"):
        print("Usage: worker_entry.py <eval|train|docling|infer>", file=sys.stderr)
        return 2
    cmd = args[0]
    raw_in = sys.stdin.read()
    req = json.loads(raw_in) if raw_in.strip() else {}

    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        dispatch = {
            "eval": _cmd_eval,
            "train": _cmd_train,
            "docling": _cmd_docling,
            "infer": _cmd_infer,
        }
        res = dispatch[cmd](req)
    finally:
        sys.stdout = real_stdout

    real_stdout.write(json.dumps(res))
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
