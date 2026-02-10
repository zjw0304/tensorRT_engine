"""Application entry point for the TensorRT inference engine."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

import uvicorn

from src.api.server import app
from src.engine.model_registry import ModelRegistry
from src.utils.config import AppConfig, load_config
from src.utils.logger import get_logger, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TensorRT Inference Engine")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument("--host", type=str, default=None, help="Server bind address")
    parser.add_argument("--port", type=int, default=None, help="Server port")
    parser.add_argument("--log-level", type=str, default=None, help="Logging level")
    return parser.parse_args()


def _apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> None:
    """Override config values with CLI arguments when provided."""
    if args.host is not None:
        config.server.host = args.host
    if args.port is not None:
        config.server.port = args.port
    if args.log_level is not None:
        config.server.log_level = args.log_level


def _auto_load_models(registry: ModelRegistry, repo_path: str, logger) -> None:
    """Discover and load models from the model repository directory."""
    repo = Path(repo_path)
    if not repo.is_dir():
        logger.warning("Model repository '%s' does not exist, skipping auto-load", repo_path)
        return

    for engine_file in sorted(repo.rglob("*.engine")):
        model_name = engine_file.stem
        try:
            registry.load_model(model_name, str(engine_file))
            logger.info("Auto-loaded model '%s' from %s", model_name, engine_file)
        except Exception:
            logger.exception("Failed to auto-load model '%s'", model_name)


def main() -> None:
    """Run the TensorRT inference server."""
    args = _parse_args()

    # Load configuration
    config = load_config(args.config)
    _apply_cli_overrides(config, args)

    # Setup logging
    setup_logging(level=config.server.log_level)
    logger = get_logger(__name__)

    # Initialize model registry
    registry = ModelRegistry()

    # Auto-load models if configured
    if config.auto_load:
        _auto_load_models(registry, config.model_repository, logger)

    # Attach state to FastAPI app
    app.state.registry = registry
    app.state.config = config

    # Graceful shutdown handler
    def _shutdown_handler(signum: int, _frame) -> None:
        logger.info("Received signal %s, shutting down", signal.Signals(signum).name)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    logger.info(
        "Starting server on %s:%d (log_level=%s)",
        config.server.host,
        config.server.port,
        config.server.log_level,
    )

    uvicorn.run(
        app,
        host=config.server.host,
        port=config.server.port,
        workers=config.server.workers,
        log_level=config.server.log_level.lower(),
    )


if __name__ == "__main__":
    main()
