"""Pre-extract PyMuPDF text + page slices + gold labels for all 402 CUAD `train` PDFs.

Writes `data/train_texts.jsonl` (relative to `cuad-opt/`) and optionally uploads it
to Modal Volume `cuad-opt-train-data:/train_texts.jsonl` so GPU/CPU training jobs load
all 402 contracts in <1 second.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pymupdf as fitz

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DATA_VOL_NAME = "cuad-opt-train-data"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-extract train_texts.jsonl for fast ML training.")
    parser.add_argument("--upload-modal", action="store_true")
    parser.add_argument("--profile", default="")
    args = parser.parse_args(argv)

    manifest = json.loads((DATA_DIR / "train_manifest.json").read_text(encoding="utf-8"))
    out_path = DATA_DIR / "train_texts.jsonl"
    empty_pdf_count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for entry in manifest:
            pdf_path = DATA_DIR / entry["pdf_rel_path"]
            txt_path = DATA_DIR / entry["txt_rel_path"]
            doc = fitz.open(str(pdf_path))
            try:
                pages = [(page.get_text("text") or "").strip() for page in doc]
            finally:
                doc.close()
            pdf_text = "\n\n".join(p for p in pages if p)
            if len(pdf_text) < 200:
                empty_pdf_count += 1
            canonical_text = txt_path.read_text(encoding="utf-8", errors="replace") if txt_path.is_file() else ""
            rec = {
                "doc_id": entry["doc_id"],
                "pdf_rel_path": entry["pdf_rel_path"],
                "pdf_text": pdf_text,
                "canonical_text": canonical_text,
                "pages": pages,
                "gold": entry["gold"],
            }
            fh.write(json.dumps(rec) + "\n")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {len(manifest)} train contracts -> {out_path} ({size_mb:.1f} MiB, low-text/scanned PDFs={empty_pdf_count})")

    if args.upload_modal:
        profile_args = ["--profile", args.profile] if args.profile else []
        subprocess.run(
            ["uv", "run", "modal", "volume", "create", TRAIN_DATA_VOL_NAME, *profile_args],
            cwd=PROJECT_ROOT,
            check=False,
        )
        subprocess.run(
            [
                "uv",
                "run",
                "modal",
                "volume",
                "put",
                "--force",
                TRAIN_DATA_VOL_NAME,
                str(out_path),
                "/train_texts.jsonl",
                *profile_args,
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        print(f"Uploaded /train_texts.jsonl to Modal volume `{TRAIN_DATA_VOL_NAME}`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
