"""One-shot Modal bootstrap for cuad-opt:
1. Deploys shared `swarm-msgboard` from ../infra if `../infra/.env.msgboard` is missing (or `--redeploy-msgboard`).
2. Creates/updates Modal secret `cuad-opt-secrets` (OPENROUTER_API_KEY, LEGION_WORLD_TOKEN, LEGION_WORLD_ADMIN_TOKEN).
3. Deploys `services/modal_app.py` (`cuad-opt-services`).
4. Writes gitignored `.env.local` (chmod 600).

Usage:
    export OPENROUTER_API_KEY="sk-or-..."
    uv run python scripts/setup_modal.py [--profile <modal-profile>]
"""

from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFRA_ROOT = PROJECT_ROOT.parent / "infra"
MSGBOARD_ENV = INFRA_ROOT / ".env.msgboard"
LOCAL_ENV = PROJECT_ROOT / ".env.local"
APP_NAME = "cuad-opt-services"
SECRET_NAME = "cuad-opt-secrets"
SPLIT_VOLUMES = (
    "cuad-opt-world-private",
    "cuad-opt-pdfs",
    "cuad-opt-train-data",
    "cuad-opt-artifacts",
    "cuad-opt-hf-cache",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap Modal services for cuad-opt.")
    parser.add_argument("--profile", default=os.environ.get("MODAL_PROFILE", ""), help="Optional Modal profile name")
    parser.add_argument("--redeploy-msgboard", action="store_true", help="Force redeploy shared swarm-msgboard")
    args = parser.parse_args(argv)

    existing = dict(dotenv_values(LOCAL_ENV)) if LOCAL_ENV.is_file() else {}
    openrouter_key = (os.environ.get("OPENROUTER_API_KEY") or existing.get("OPENROUTER_API_KEY") or "").strip()
    typesafe_key = (os.environ.get("TYPESAFE_API_KEY") or existing.get("TYPESAFE_API_KEY") or "").strip()
    if not openrouter_key:
        print("Error: export OPENROUTER_API_KEY (or set it in .env.local) before running setup_modal.py", file=sys.stderr)
        return 2

    profile_args = ["--profile", args.profile] if args.profile else []
    env = dict(os.environ)
    if args.profile:
        env["MODAL_PROFILE"] = args.profile

    # 1. Ensure shared swarm-msgboard is deployed.
    if args.redeploy_msgboard or not MSGBOARD_ENV.is_file():
        print("Bootstrapping shared `swarm-msgboard` from ../infra...")
        subprocess.run(
            ["uv", "run", "python", "setup_msgboard.py", *profile_args],
            cwd=INFRA_ROOT,
            env=env,
            check=True,
        )

    # 2. Mint or reuse World tokens and push Modal Secret.
    world_tok = (existing.get("LEGION_WORLD_TOKEN") or secrets.token_hex(24)).strip()
    admin_tok = (existing.get("LEGION_WORLD_ADMIN_TOKEN") or secrets.token_hex(24)).strip()

    secret_pairs = [
        f"OPENROUTER_API_KEY={openrouter_key}",
        f"LEGION_WORLD_TOKEN={world_tok}",
        f"LEGION_WORLD_ADMIN_TOKEN={admin_tok}",
    ]
    if typesafe_key:
        secret_pairs.append(f"TYPESAFE_API_KEY={typesafe_key}")

    print(f"Creating/updating Modal secret `{SECRET_NAME}`...")
    subprocess.run(
        [
            "uv",
            "run",
            "modal",
            "secret",
            "create",
            SECRET_NAME,
            "--force",
            *profile_args,
            *secret_pairs,
        ],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )

    # 3. Ensure split Modal volumes exist before deploying cuad-opt-services.
    for vol_name in SPLIT_VOLUMES:
        subprocess.run(
            ["uv", "run", "modal", "volume", "create", vol_name, *profile_args],
            cwd=PROJECT_ROOT,
            env=env,
            check=False,
        )

    # 4. Deploy cuad-opt-services.
    print(f"Deploying Modal app `{APP_NAME}`...")
    subprocess.run(
        ["uv", "run", "modal", "deploy", "services/modal_app.py", *profile_args],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )

    import modal

    if args.profile:
        os.environ["MODAL_PROFILE"] = args.profile
    world_url = modal.Cls.from_name(APP_NAME, "WorldService")().web.get_web_url()

    LOCAL_ENV.write_text(
        "\n".join(
            [
                f"CUAD_WORLD_URL={world_url}",
                f"LEGION_WORLD_TOKEN={world_tok}",
                f"LEGION_WORLD_ADMIN_TOKEN={admin_tok}",
                f"OPENROUTER_API_KEY={openrouter_key}",
                *([f"TYPESAFE_API_KEY={typesafe_key}"] if typesafe_key else []),
                *([f"MODAL_PROFILE={args.profile}"] if args.profile else []),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.chmod(LOCAL_ENV, 0o600)

    msg_env = dict(dotenv_values(MSGBOARD_ENV)) if MSGBOARD_ENV.is_file() else {}
    print(f"\nModal services deployed and {LOCAL_ENV} written (chmod 600).")
    print(f"  Msgboard UI: {msg_env.get('MSGBOARD_URL', '(not configured)')}")
    print(f"  World API:   {world_url}")
    print("  Data upload: uv run python scripts/prepare_cuad.py --upload-modal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
