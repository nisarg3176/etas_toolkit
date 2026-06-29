"""Project-wide logging configuration with optional ``rich`` formatting."""

from __future__ import annotations

import logging

__all__ = ["set_up_logging", "get_logger"]


def set_up_logging(level: int | str = logging.INFO, use_rich: bool = True) -> None:
    """Configure the root logger once for the whole toolkit.

    Args:
        level: Logging level (e.g. ``logging.INFO`` or ``"DEBUG"``).
        use_rich: If ``True`` and ``rich`` is installed, use a colourised
            handler; otherwise fall back to plain formatting.
    """
    handlers: list[logging.Handler]
    if use_rich:
        try:
            from rich.logging import RichHandler

            handlers = [RichHandler(rich_tracebacks=True, show_path=False)]
            fmt = "%(message)s"
        except ImportError:
            handlers = [logging.StreamHandler()]
            fmt = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
    else:
        handlers = [logging.StreamHandler()]
        fmt = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"

    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger.

    Args:
        name: Logger name, conventionally ``__name__`` of the caller.

    Returns:
        A configured :class:`logging.Logger`.
    """
    return logging.getLogger(name)
