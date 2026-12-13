"""
Configure terminal and file logging for the backend modules.
"""

import logging

from pathlib import Path
from rich.theme import Theme
from rich.console import Console
from rich.logging import RichHandler
from logging.handlers import RotatingFileHandler


def configure_logging(
    level: int = logging.INFO, *, log_file: str | Path | None = None
) -> None:
    """
    Set up colored console logs and optional rotating file logs for modules under src.
    """
    logger = logging.getLogger("src")
    logger.setLevel(level)
    logger.propagate = False

    if not any(isinstance(handler, RichHandler) for handler in logger.handlers):
        logger.addHandler(
            RichHandler(
                console=Console(
                    stderr=True,
                    theme=Theme(
                        {
                            "logging.level.info": "green",
                            "logging.level.warning": "yellow",
                            "logging.level.error": "bold red",
                        }
                    ),
                ),
                show_path=False,
                rich_tracebacks=True,
            )
        )

    if log_file is not None:
        path = Path(log_file).resolve()
        if not any(
            isinstance(handler, RotatingFileHandler)
            and handler.baseFilename == str(path)
            for handler in logger.handlers
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                filename=path,
                maxBytes=2 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setFormatter(
                fmt=logging.Formatter(
                    fmt="%(asctime)s %(levelname)s %(name)s %(message)s"
                ),
            )
            logger.addHandler(hdlr=file_handler)
