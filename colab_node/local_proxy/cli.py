"""Command-line entrypoint: load config, configure logging and run uvicorn."""

# 1. Standard Library
import logging
from pathlib import Path
from typing import Any

# 2. Third-Party Libraries
import uvicorn

# 3. Local Application / Library
from colab_node.local_proxy.app import create_local_proxy_app
from colab_node.local_proxy.config import load_local_proxy_config


logger = logging.getLogger("colab_node.local_proxy")


def _configure_logging(log_file: str) -> None:
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers: list[logging.Handler] = [
            logging.FileHandler(log_file, encoding="utf-8")
        ]
    else:
        handlers = [logging.StreamHandler()]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    """CLI entrypoint for `python -m colab_node.local_proxy`."""
    cfg = load_local_proxy_config()
    _configure_logging(cfg.log_file)
    logger.info(
        "Starting local auto-wakeup proxy on http://%s:%s (upstream=%s, session=%s, gpu=%s, profile=%s, idle=%ss)",
        cfg.host,
        cfg.port,
        cfg.upstream_host_port,
        cfg.session_name,
        cfg.gpu,
        cfg.profile,
        int(cfg.idle_timeout_seconds),
    )
    proxy_app = create_local_proxy_app(config=cfg, start_watchdog=True)
    run_kwargs: dict[str, Any] = {
        "host": cfg.host,
        "port": cfg.port,
        "log_level": "info",
    }
    if cfg.log_file:
        run_kwargs["log_config"] = None
    uvicorn.run(proxy_app, **run_kwargs)

