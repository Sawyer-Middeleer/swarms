"""Fixed contract between the cuad-opt evaluator and agent-owned pipeline code.

Agents may edit `extract.py` and add helper modules inside `cuad_pipeline/`,
but must preserve the `extract(pdf_path, clauses, ctx) -> dict[str, list[str]]` signature.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ClauseSpec:
    """One target clause category to extract from a commercial contract."""

    name: str
    description: str


@dataclass
class RuntimeContext:
    """Metered runtime services injected by the evaluator into `extract()`."""

    openai_base_url: str
    openai_api_key: str
    doc_id: str = ""
    artifacts_dir: Path | None = None
    default_model: str = "thinkingmachines/inkling-2-mini"
    _docling_fn: Callable[[Path, list[int] | None], dict[str, Any]] | None = field(default=None, repr=False)
    _infer_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = field(default=None, repr=False)
    _jev_fn: Callable[[str, dict[str, Any], str, bool], dict[str, Any]] | None = field(default=None, repr=False)

    def parse_pdf_docling(self, pdf_path: Path, pages: list[int] | None = None) -> dict[str, Any]:
        """Parse a PDF (or specific 1-indexed pages) on a metered Modal L4 GPU using Docling."""
        if self._docling_fn is None:
            raise RuntimeError("Docling GPU parser is not configured in this RuntimeContext")
        return self._docling_fn(pdf_path, pages)

    def infer_artifact(self, artifact_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Invoke an agent-trained model artifact (`predict.py`) on a metered Modal L4 GPU."""
        if self._infer_fn is None:
            raise RuntimeError("GPU artifact inference is not configured in this RuntimeContext")
        return self._infer_fn(artifact_name, payload)

    def jev_query(
        self,
        state: str,
        questions: dict[str, Any],
        *,
        model: str = "jev-latest",
        long_context: bool = False,
    ) -> dict[str, Any]:
        """Query TypeSafe AI's discriminative System One model (`Jev`) via metered proxy ($0.042/1M input, $0 output)."""
        if self._jev_fn is None:
            raise RuntimeError("TypeSafe Jev proxy is not configured in this RuntimeContext")
        return self._jev_fn(state, questions, model, long_context)
