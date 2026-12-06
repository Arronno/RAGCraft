"""
Configure terminal logging for the backend modules.
"""

import logging

from rich.theme import Theme
from rich.console import Console
from rich.logging import RichHandler


def configure_logging(level: int = logging.INFO) -> None:
    """
    Set up colored logs once for modules under src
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
