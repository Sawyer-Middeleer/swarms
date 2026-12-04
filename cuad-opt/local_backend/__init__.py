"""Zero-Modal-cost local execution backend for `cuad-opt`.

Keeps all Docker worker and local ASGI runtime code strictly outside `services/`
so Modal images never pick up local execution dependencies.
"""

from __future__ import annotations

from local_backend.msgboard_server import (
    DEFAULT_MSGBOARD_PORT,
    LocalMsgboardService,
    build_local_msgboard_asgi,
)
from local_backend.world_server import (
    DEFAULT_WORLD_PORT,
    EVAL_IMAGE_NAME,
    GPU_IMAGE_NAME,
    DockerWorkerPool,
    LocalCuadOptWorld,
    LocalWorldService,
    build_local_world_asgi,
    rewrite_container_callback_url,
)

__all__ = [
    "DEFAULT_MSGBOARD_PORT",
    "DEFAULT_WORLD_PORT",
    "EVAL_IMAGE_NAME",
    "GPU_IMAGE_NAME",
    "DockerWorkerPool",
    "LocalCuadOptWorld",
    "LocalMsgboardService",
    "LocalWorldService",
    "build_local_msgboard_asgi",
    "build_local_world_asgi",
    "rewrite_container_callback_url",
]
