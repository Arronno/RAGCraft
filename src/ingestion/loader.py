"""
Read TXT, Markdown, and PDF files.
"""


import logging
import pymupdf

from pathlib import Path
from pydantic import BaseModel, PositiveInt


logger = logging.getLogger(__name__)


class LoadedText(BaseModel):
    """
    Text extracted from a file and the filename it came from.
    """

    filename: str
    text: str


class TextDocument(LoadedText):
    """
    Contents of a TXT file.
    """


class MarkdownDocument(LoadedText):
    """
    Contents of a Markdown file.
    """


class PDFPage(LoadedText):
    """
    Text from one PDF page, counting pages from 1.
    """

    page_number: PositiveInt


def extract_text(filename: str | Path) -> list[TextDocument | MarkdownDocument | PDFPage]:
    """
    Read a UTF-8 TXT or Markdown file or return one result per PDF page.

    Raises:
        ValueError: The file extension is unsupported.
    """
    path = Path(filename)
    extension = path.suffix.lower()

    if extension == ".txt":
        text = path.read_text(encoding="utf-8")
        logger.info("Loaded TXT document")
        return [TextDocument(filename=path.name, text=text)]

    if extension in {".md", ".markdown"}:
        text = path.read_text(encoding="utf-8")
        logger.info("Loaded Markdown document")
        return [MarkdownDocument(filename=path.name, text=text)]

    if extension == ".pdf":
        with pymupdf.open(path) as pdf:
            pages = [
                PDFPage(
                    filename=path.name,
                    text=page.get_text(),
                    page_number=page_number,
                )
                for page_number, page in enumerate(pdf, start=1)
            ]
        logger.info("Loaded PDF (%d pages)", len(pages))
        return pages

    logger.warning("Rejected document with an unsupported file type")
    raise ValueError(f"Unsupported document type: {path.name}")
