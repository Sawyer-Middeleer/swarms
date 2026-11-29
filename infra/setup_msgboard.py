"""Bootstrap or redeploy the shared `swarm-msgboard` Modal service.

Usage:
    cd /Users/sawmid/swarms/infra
    uv run python setup_msgboard.py [--profile sawyer-63696]
"""

from __future__ import annotations

import argparse
import base64
import os
import secrets
import subprocess
from pathlib import Path

from dotenv import dotenv_values

INFRA_ROOT = Path(__file__).resolve().parent
ENV_FILE = INFRA_ROOT / ".env.msgboard"
APP_NAME = "swarm-msgboard"
SECRET_NAME = "swarm-msgboard-secrets"


def _mint_msgboard_token() -> str:
    cred_id = secrets.token_hex(8)
    raw = secrets.token_bytes(32)
    secret_text = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return f"fbt_{cred_id}.{secret_text}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy shared Modal Msgboard service and save credentials.")
    parser.add_argument("--profile", default=os.environ.get("MODAL_PROFILE", ""), help="Optional Modal profile name")
    args = parser.parse_args(argv)

    existing = dict(dotenv_values(ENV_FILE)) if ENV_FILE.is_file() else {}
    board_tok = (os.environ.get("MSGBOARD_OPERATOR_TOKEN") or existing.get("MSGBOARD_OPERATOR_TOKEN") or "").strip()
    if not board_tok:
        board_tok = _mint_msgboard_token()

    profile_args = ["--profile", args.profile] if args.profile else []
    env = dict(os.environ)
    if args.profile:
        env["MODAL_PROFILE"] = args.profile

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
            f"MSGBOARD_OPERATOR_TOKEN={board_tok}",
        ],
        cwd=INFRA_ROOT,
        env=env,
        check=True,
    )

    print(f"Deploying Modal app `{APP_NAME}`...")
    subprocess.run(
        ["uv", "run", "modal", "deploy", "msgboard_app.py", *profile_args],
        cwd=INFRA_ROOT,
        env=env,
        check=True,
    )

    import modal

    if args.profile:
        os.environ["MODAL_PROFILE"] = args.profile
    msgboard_url = modal.Cls.from_name(APP_NAME, "MsgboardService")().web.get_web_url()

    ENV_FILE.write_text(
        f"MSGBOARD_URL={msgboard_url}\nMSGBOARD_OPERATOR_TOKEN={board_tok}\n",
        encoding="utf-8",
    )
    os.chmod(ENV_FILE, 0o600)

    print(f"\nDeployed `{APP_NAME}` and wrote {ENV_FILE} (chmod 600).")
    print(f"  Msgboard UI: {msgboard_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
