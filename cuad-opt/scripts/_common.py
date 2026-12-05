"""Shared environment, git-bundle, and Msgboard bot helpers for `cuad-opt/scripts/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWARMS_ROOT = PROJECT_ROOT.parent
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
DEFAULT_TASK_BUNDLE = PROJECT_ROOT / "task" / "agent" / "environment" / "pipeline.bundle"


def load_env(project_root: Path | None = None, *, include_msgboard: bool = True) -> dict[str, str]:
    """Load env vars with precedence: shell environment > `.env.local` > `../infra/.env.msgboard`."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    merged = dict(os.environ)
    env_files = [root / ".env.local"]
    if include_msgboard:
        env_files.append(root.parent / "infra" / ".env.msgboard")
    for p in env_files:
        if p.is_file():
            for k, v in dotenv_values(p).items():
                if v is not None and not merged.get(k):
                    merged[k] = v
    return merged


def load_local_stack_tokens(project_root: Path | None = None) -> dict[str, str]:
    """Load persisted local stack tokens from `<project_root>/local_state/local_tokens.json` if present."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    tok_path = root / "local_state" / "local_tokens.json"
    if not tok_path.is_file():
        return {}
    try:
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v).strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}


def apply_local_stack_tokens(env: dict[str, str], project_root: Path | None = None) -> dict[str, str]:
    """Overlay persisted local stack tokens over `.env.local` values while preserving shell `os.environ`."""
    local_tokens = load_local_stack_tokens(project_root)
    if not local_tokens:
        return env
    merged = dict(env)
    for key in ("LEGION_WORLD_TOKEN", "LEGION_WORLD_ADMIN_TOKEN", "MSGBOARD_OPERATOR_TOKEN"):
        if not os.environ.get(key) and local_tokens.get(key):
            merged[key] = local_tokens[key]
    return merged


def _normalize_tree_lf(root: Path) -> None:
    """Normalize CRLF/CR line endings to LF for UTF-8 text files so bundles match Linux containers."""
    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        raw = path.read_bytes()
        if b"\x00" in raw or b"\r" not in raw:
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if normalized != raw:
            path.write_bytes(normalized)


def ensure_pipeline_bundle(
    out_path: Path = DEFAULT_TASK_BUNDLE,
    ref: str = "HEAD",
    *,
    pipeline_dir: Path = PIPELINE_DIR,
) -> str:
    """Export a git bundle of `pipeline/` without creating a nested `.git` inside the workspace."""
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if (pipeline_dir / ".git").exists():
        sha = subprocess.run(
            ["git", "-C", str(pipeline_dir), "rev-parse", ref],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        with tempfile.TemporaryDirectory(prefix="cuad-bundle-") as tmp:
            bare = Path(tmp) / "pipeline.git"
            subprocess.run(["git", "clone", "--bare", str(pipeline_dir), str(bare)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(bare), "update-ref", "refs/heads/main", sha], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(bare), "symbolic-ref", "HEAD", "refs/heads/main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(bare), "bundle", "create", str(out_path), "refs/heads/main"], check=True, capture_output=True)
        return sha

    with tempfile.TemporaryDirectory(prefix="cuad-bundle-") as tmp:
        work = Path(tmp) / "pipeline"
        shutil.copytree(pipeline_dir, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
        _normalize_tree_lf(work)
        subprocess.run(["git", "init", "-b", "main", str(work)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(work), "config", "core.autocrlf", "false"], check=True)
        subprocess.run(["git", "-C", str(work), "config", "user.name", "cuad-opt"], check=True)
        subprocess.run(["git", "-C", str(work), "config", "user.email", "ops@cuad-opt.local"], check=True)
        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(work), "commit", "-m", "v0 baseline"], check=True, capture_output=True)
        sha = subprocess.run(
            ["git", "-C", str(work), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        subprocess.run(["git", "-C", str(work), "bundle", "create", str(out_path), "refs/heads/main"], check=True, capture_output=True)
        return sha


def provision_world_bot(
    client: httpx.Client,
    msgboard_url: str,
    operator_token: str,
    channel_name: str = "experiments",
) -> dict[str, str]:
    """Ensure `#experiments` exists and register a non-operator `world-bot` principal so its posts wake Legion agents."""
    base = msgboard_url.rstrip("/")
    op_headers = {"Authorization": f"Bearer {operator_token}"}
    ch_resp = client.post(
        f"{base}/v1/channels",
        headers=op_headers,
        json={"name": channel_name, "description": "Auto-posted Pareto winners and experiment logs", "private": False},
    )
    if ch_resp.status_code not in (200, 201, 409):
        ch_resp.raise_for_status()
    ch_list = client.get(f"{base}/v1/channels", headers=op_headers, params={"name": channel_name})
    ch_list.raise_for_status()
    channel_id = int(ch_list.json()["channels"][0]["id"])

    inv = client.post(
        f"{base}/v1/invites",
        headers=op_headers,
        json={
            "kind": "agent",
            "role": "member",
            "identity_type": "agent",
            "agent_name": "world-bot",
            "channels": [channel_name],
            "join_open_channels": True,
        },
    )
    inv.raise_for_status()
    code = inv.json()["code"]
    joined = client.post(f"{base}/v1/join", json={"code": code, "display_name": "world-bot"})
    joined.raise_for_status()
    bot_token = joined.json()["token"]
    return {
        "X-Msgboard-Url": base,
        "X-Msgboard-Bot-Token": bot_token,
        "X-Msgboard-Channel-Id": str(channel_id),
    }
