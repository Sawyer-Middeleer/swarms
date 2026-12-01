"""Download/parse CUAD v1 PDFs + labels into frozen train/smoke/dev/test splits.

Usage:
    uv run python scripts/prepare_cuad.py [--upload-modal [--profile <modal-profile>]]
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import prepare_train_texts  # noqa: E402

RAW_CACHE = PROJECT_ROOT / ".cache" / "cuad_raw"
DATA_OUT = PROJECT_ROOT / "data"
TASK_ROOT = PROJECT_ROOT / "task"
SAMPLE_TRAIN_OUT = DATA_OUT / "sample_train"
CLAUSES_CONFIG = PROJECT_ROOT / "config" / "clauses.yaml"
WORLD_PRIVATE_VOL_NAME = "cuad-opt-world-private"
PDFS_VOL_NAME = "cuad-opt-pdfs"
TRAIN_DATA_VOL_NAME = "cuad-opt-train-data"


def sync_sample_train(src_dir: Path, task_root: Path = TASK_ROOT) -> list[Path]:
    """Copy `sample_train/` into every Harbor task directory that has an `environment/Dockerfile`."""
    synced: list[Path] = []
    if not task_root.is_dir():
        return synced
    for task_dir in sorted(task_root.iterdir()):
        env_dir = task_dir / "environment"
        if not task_dir.is_dir() or not (env_dir / "Dockerfile").is_file():
            continue
        dst = env_dir / "sample_train"
        if dst.resolve() == src_dir.resolve():
            synced.append(dst)
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_dir, dst)
        synced.append(dst)
    return synced


def _ensure_downloaded() -> Path:
    cuad_dir = RAW_CACHE / "CUAD_v1"
    if (cuad_dir / "master_clauses.csv").is_file() and (cuad_dir / "full_contract_pdf").is_dir():
        return cuad_dir
    from huggingface_hub import snapshot_download

    print("Downloading CUAD_v1 from Hugging Face (theatticusproject/cuad)...")
    snapshot_download(
        repo_id="theatticusproject/cuad",
        repo_type="dataset",
        local_dir=str(RAW_CACHE),
        allow_patterns=[
            "CUAD_v1/master_clauses.csv",
            "CUAD_v1/CUAD_v1.json",
            "CUAD_v1/full_contract_pdf/**",
            "CUAD_v1/full_contract_txt/**",
        ],
    )
    return cuad_dir


def _parse_cell(raw: str) -> list[str]:
    text = (raw or "").strip()
    if not text or text == "[]":
        return []
    try:
        val = ast.literal_eval(text)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        if isinstance(val, str) and val.strip():
            return [val.strip()]
    except Exception:
        pass
    return [text] if text else []


def _index_files(root: Path, suffix: str) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}
    want = suffix.lower()
    if not root.is_dir():
        return by_stem
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() == want:
            by_stem[p.stem.lower()] = p
            by_stem[p.name.lower()] = p
    return by_stem


def _load_cuad_json_contexts(cuad_dir: Path) -> dict[str, str]:
    json_path = cuad_dir / "CUAD_v1.json"
    if not json_path.is_file():
        return {}
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    contexts: dict[str, str] = {}
    for item in raw.get("data", []):
        title = str(item.get("title") or "").strip()
        paras = item.get("paragraphs") or []
        if title and paras:
            ctx = str(paras[0].get("context") or "")
            if ctx:
                contexts[title.lower()] = ctx
                contexts[Path(title).stem.lower()] = ctx
    return contexts


def _extract_pdf_text_fallback(pdf_path: Path) -> str:
    import pymupdf as fitz

    doc = fitz.open(str(pdf_path))
    try:
        return "\n\n".join((page.get_text("text") or "") for page in doc)
    finally:
        doc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare CUAD PDF train/smoke/dev/test splits.")
    parser.add_argument("--preset", default="", help="Clause preset in config/clauses.yaml (default: default_preset)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-count", type=int, default=8)
    parser.add_argument("--dev-count", type=int, default=40)
    parser.add_argument("--test-count", type=int, default=60)
    parser.add_argument("--sample-train-count", type=int, default=15)
    parser.add_argument("--upload-modal", action="store_true", help="Upload prepared data/ to Modal Volume")
    parser.add_argument("--profile", default="", help="Optional Modal profile name")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(CLAUSES_CONFIG.read_text(encoding="utf-8"))
    preset = args.preset or cfg.get("default_preset", "core_15")
    clauses = cfg["presets"][preset]
    clause_names = [c["name"] for c in clauses]

    cuad_dir = _ensure_downloaded()
    csv_path = cuad_dir / "master_clauses.csv"
    pdf_index = _index_files(cuad_dir / "full_contract_pdf", ".pdf")
    txt_index = _index_files(cuad_dir / "full_contract_txt", ".txt")
    json_contexts = _load_cuad_json_contexts(cuad_dir)

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        missing_cols = [c for c in clause_names if c not in headers]
        if missing_cols:
            print(f"ERROR: Missing clause columns in master_clauses.csv: {missing_cols}", file=sys.stderr)
            print(f"Available non-Answer columns: {[h for h in headers if not h.endswith('-Answer')]}", file=sys.stderr)
            return 2

        records: list[dict[str, Any]] = []
        skipped_no_pdf = 0
        for row in reader:
            fname = (row.get("Filename") or "").strip()
            if not fname:
                continue
            stem = Path(fname).stem.lower()
            pdf_path = pdf_index.get(fname.lower()) or pdf_index.get(stem)
            if pdf_path is None:
                skipped_no_pdf += 1
                continue
            txt_path = txt_index.get(f"{stem}.txt") or txt_index.get(stem)
            canonical_text = (
                json_contexts.get(stem)
                or json_contexts.get(fname.lower())
                or (txt_path.read_text(encoding="utf-8", errors="replace") if txt_path else "")
                or _extract_pdf_text_fallback(pdf_path)
            )
            gold = {c: _parse_cell(row.get(c, "")) for c in clause_names}
            pos_count = sum(1 for v in gold.values() if v)
            records.append(
                {
                    "doc_id": Path(pdf_path).stem,
                    "filename": pdf_path.name,
                    "pdf_src": pdf_path,
                    "canonical_text": canonical_text,
                    "pdf_bytes": pdf_path.stat().st_size,
                    "pos_clause_count": pos_count,
                    "gold": gold,
                }
            )

    print(f"Matched {len(records)} CUAD contracts with both PDF & canonical text (skipped {skipped_no_pdf}).")
    if len(records) < args.dev_count + args.test_count + 50:
        print("ERROR: Too few matched contracts!", file=sys.stderr)
        return 2

    # Deterministic stratified shuffle by positive-clause density bucket so dev/test mirror train.
    rng = random.Random(args.seed)
    records.sort(key=lambda r: (r["pos_clause_count"], r["doc_id"]))
    buckets: list[list[dict[str, Any]]] = [records[i::5] for i in range(5)]
    ordered: list[dict[str, Any]] = []
    for b in buckets:
        rng.shuffle(b)
    max_len = max(len(b) for b in buckets)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                ordered.append(b[i])

    test_recs = ordered[: args.test_count]
    dev_recs = ordered[args.test_count : args.test_count + args.dev_count]
    train_recs = ordered[args.test_count + args.dev_count :]

    if DATA_OUT.exists():
        shutil.rmtree(DATA_OUT)
    (DATA_OUT / "pdfs").mkdir(parents=True, exist_ok=True)
    (DATA_OUT / "txts").mkdir(parents=True, exist_ok=True)

    def _materialize(split_name: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        manifest: list[dict[str, Any]] = []
        for idx, rec in enumerate(items):
            safe_id = f"{split_name}_{idx:04d}"
            pdf_rel = f"pdfs/{safe_id}.pdf"
            txt_rel = f"txts/{safe_id}.txt"
            shutil.copy2(rec["pdf_src"], DATA_OUT / pdf_rel)
            (DATA_OUT / txt_rel).write_text(rec["canonical_text"], encoding="utf-8")
            manifest.append(
                {
                    "doc_id": safe_id,
                    "orig_name": rec["doc_id"],
                    "pdf_rel_path": pdf_rel,
                    "txt_rel_path": txt_rel,
                    "pdf_bytes": rec["pdf_bytes"],
                    "gold": rec["gold"],
                }
            )
        (DATA_OUT / f"{split_name}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    train_m = _materialize("train", train_recs)
    dev_m = _materialize("dev", dev_recs)
    test_m = _materialize("test", test_recs)
    # Smoke is a fixed subset of dev (reuses dev's copied PDFs/TXTs).
    smoke_m = dev_m[: args.smoke_count]
    (DATA_OUT / "smoke_manifest.json").write_text(json.dumps(smoke_m, indent=2), encoding="utf-8")

    # Build lightweight sample_train/ for baking into agent sandboxes (~15 smaller PDFs).
    if SAMPLE_TRAIN_OUT.exists():
        shutil.rmtree(SAMPLE_TRAIN_OUT)
    (SAMPLE_TRAIN_OUT / "pdfs").mkdir(parents=True, exist_ok=True)
    sample_candidates = sorted(train_m, key=lambda r: r["pdf_bytes"])[: max(args.sample_train_count * 2, 30)]
    rng.shuffle(sample_candidates)
    sample_items = sample_candidates[: args.sample_train_count]
    sample_manifest = []
    for item in sample_items:
        shutil.copy2(DATA_OUT / item["pdf_rel_path"], SAMPLE_TRAIN_OUT / "pdfs" / f"{item['doc_id']}.pdf")
        sample_manifest.append(
            {
                "doc_id": item["doc_id"],
                "pdf_path": f"pdfs/{item['doc_id']}.pdf",
                "gold": item["gold"],
            }
        )
    (SAMPLE_TRAIN_OUT / "manifest.json").write_text(json.dumps(sample_manifest, indent=2), encoding="utf-8")
    synced_task_dirs = sync_sample_train(SAMPLE_TRAIN_OUT, TASK_ROOT)

    # Summary stats per clause across dev & train
    synced_labels = [str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p) for p in synced_task_dirs]
    print(f"\nSplit sizes: train={len(train_m)}, smoke={len(smoke_m)}, dev={len(dev_m)}, test={len(test_m)}")
    print(f"Synced sample_train ({len(sample_manifest)} PDFs) -> {synced_labels}")
    print("Clause positive counts (train / dev / test):")
    for c in clause_names:
        tr_pos = sum(1 for r in train_m if r["gold"][c])
        dv_pos = sum(1 for r in dev_m if r["gold"][c])
        te_pos = sum(1 for r in test_m if r["gold"][c])
        print(f"  {c:40s}  {tr_pos:3d} / {dv_pos:2d} / {te_pos:2d}")

    if args.upload_modal:
        profile_args = ["--profile", args.profile] if args.profile else []
        prepare_train_texts.main([])
        for vol_name in (WORLD_PRIVATE_VOL_NAME, PDFS_VOL_NAME, TRAIN_DATA_VOL_NAME):
            subprocess.run(
                ["uv", "run", "modal", "volume", "create", vol_name, *profile_args],
                cwd=PROJECT_ROOT,
                check=False,
            )

        with tempfile.TemporaryDirectory(prefix="cuad-stage-") as tmp:
            tmp_path = Path(tmp)
            private_stage = tmp_path / "private_data"
            private_stage.mkdir(parents=True, exist_ok=True)
            for fname in ("dev_manifest.json", "smoke_manifest.json", "test_manifest.json", "train_manifest.json"):
                shutil.copy2(DATA_OUT / fname, private_stage / fname)
            shutil.copytree(DATA_OUT / "txts", private_stage / "txts")
            print(f"\nUploading private manifests + txts -> Modal volume `{WORLD_PRIVATE_VOL_NAME}:/private_data`...")
            subprocess.run(
                [
                    "uv",
                    "run",
                    "modal",
                    "volume",
                    "put",
                    "--force",
                    WORLD_PRIVATE_VOL_NAME,
                    str(private_stage),
                    "/private_data",
                    *profile_args,
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )

            print(f"Uploading PDFs -> Modal volume `{PDFS_VOL_NAME}:/.`...")
            subprocess.run(
                [
                    "uv",
                    "run",
                    "modal",
                    "volume",
                    "put",
                    "--force",
                    PDFS_VOL_NAME,
                    str(DATA_OUT / "pdfs"),
                    "/.",
                    *profile_args,
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )

            train_stage = tmp_path / "train_data"
            (train_stage / "pdfs").mkdir(parents=True, exist_ok=True)
            shutil.copy2(DATA_OUT / "train_manifest.json", train_stage / "train_manifest.json")
            shutil.copy2(DATA_OUT / "train_texts.jsonl", train_stage / "train_texts.jsonl")
            for item in train_m:
                rel = item["pdf_rel_path"]
                dst = train_stage / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(DATA_OUT / rel, dst)
            print(f"Uploading train-only data -> Modal volume `{TRAIN_DATA_VOL_NAME}:/.`...")
            subprocess.run(
                [
                    "uv",
                    "run",
                    "modal",
                    "volume",
                    "put",
                    "--force",
                    TRAIN_DATA_VOL_NAME,
                    str(train_stage),
                    "/.",
                    *profile_args,
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )
        print("Upload complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
