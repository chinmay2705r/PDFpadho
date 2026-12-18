from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path

from pypdf import PdfReader


@dataclass
class PageText:
    """Extracted text for one PDF page (page_number is the 1-based PDF position)."""

    file_name: str
    page_number: int
    text: str


class PDFLoadError(Exception):
    """Raised when a PDF cannot be opened or read."""


class BlankPDFError(PDFLoadError):
    """Raised when a PDF opens cleanly but has no extractable text."""


def _resolve_file_name(source: object, file_name: str | None) -> str:
    """Pick a base file name for display and error messages."""
    if file_name:
        return os.path.basename(file_name) or "uploaded.pdf"
    if isinstance(source, (str, Path)):
        return os.path.basename(str(source)) or "uploaded.pdf"
    raw_name = getattr(source, "name", None)
    if isinstance(raw_name, (str, Path)) and str(raw_name):
        return os.path.basename(str(raw_name)) or "uploaded.pdf"
    return "uploaded.pdf"


def load_pdf(source: object, file_name: str | None = None) -> list[PageText]:
    """Extract non-empty page texts from a PDF path or file-like object."""
    resolved_name = _resolve_file_name(source, file_name)

    if not isinstance(source, (str, Path)):
        seek = getattr(source, "seek", None)
        if callable(seek):
            try:
                seek(0)
            except io.UnsupportedOperation:
                pass

    try:
        reader = PdfReader(source)
    except Exception as exc:
        raise PDFLoadError(
            f"Could not open '{resolved_name}'. The file may be empty, corrupted, or not a valid PDF."
        ) from exc

    if reader.is_encrypted:
        # Some PDFs are encrypted with an empty password and can still be read without asking the user.
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise PDFLoadError(
                f"'{resolved_name}' is password-protected and cannot be opened."
            ) from exc
        if not unlocked:
            raise PDFLoadError(
                f"'{resolved_name}' is password-protected and cannot be opened."
            )

    try:
        pdf_pages = reader.pages
    except Exception as exc:
        raise PDFLoadError(
            f"Could not read pages from '{resolved_name}'."
        ) from exc

    pages: list[PageText] = []
    # Use the 1-based position in the PDF rather than any page number printed in the document.
    for page_number, page in enumerate(pdf_pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            continue
        cleaned_text = raw_text.replace("\x00", "").strip()
        if cleaned_text:
            pages.append(
                PageText(
                    file_name=resolved_name,
                    page_number=page_number,
                    text=cleaned_text,
                )
            )

    if not pages:
        raise BlankPDFError(
            f"No readable text was found in '{resolved_name}'. It may be a scanned PDF that needs OCR."
        )

    return pages


def load_pdfs(files: list[tuple[str, object]]) -> tuple[list[PageText], list[str]]:
    """Load multiple PDFs, returning extracted pages and messages for skipped files."""
    all_pages: list[PageText] = []
    skipped_messages: list[str] = []
    for file_name, source in files:
        try:
            all_pages.extend(load_pdf(source, file_name=file_name))
        except PDFLoadError as exc:
            skipped_messages.append(str(exc))
    return all_pages, skipped_messages
