from __future__ import annotations

import io

from pypdf import PdfReader, PdfWriter
import pytest

from src.pdf_loader import (
    BlankPDFError,
    PDFLoadError,
    PageText,
    load_pdf,
    load_pdfs,
)


def make_text_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF in memory with one page per string."""
    objects: list[bytes] = []
    kids_refs = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))

    # Object 1: Catalog, Object 2: Pages tree, Object 3: Helvetica font.
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids_refs}] /Count {len(pages)} >>".encode("ascii")
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, text in enumerate(pages):
        content_id = 5 + 2 * i
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects.append(page_dict)

        if text:
            escaped = (
                text.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        else:
            stream = b""
        content_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        objects.append(content_obj)

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]

    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_offset = len(out)
    total_objects = len(objects) + 1
    out.extend(f"xref\n0 {total_objects}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    out.extend(
        (
            f"trailer\n<< /Size {total_objects} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def make_blank_pdf(num_pages: int = 2) -> bytes:
    """Create a PDF containing only blank pages."""
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_encrypted_pdf(password: str = "secret") -> bytes:
    """Create a password-protected PDF containing one text page."""
    reader = PdfReader(io.BytesIO(make_text_pdf(["Secret chapter"])))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_reads_pages_with_numbers() -> None:
    pdf_bytes = make_text_pdf(
        ["Alpha chapter text", "Beta chapter text", "Gamma chapter text"]
    )
    pages = load_pdf(io.BytesIO(pdf_bytes), file_name="biology.pdf")

    assert len(pages) == 3
    assert all(isinstance(page, PageText) for page in pages)
    assert [page.page_number for page in pages] == [1, 2, 3]
    assert [page.file_name for page in pages] == ["biology.pdf"] * 3
    assert "Alpha" in pages[0].text
    assert "Beta" in pages[1].text
    assert "Gamma" in pages[2].text


def test_blank_pages_are_skipped() -> None:
    pdf_bytes = make_text_pdf(["First page content", "", "Third page content"])
    pages = load_pdf(io.BytesIO(pdf_bytes), file_name="notes.pdf")

    assert len(pages) == 2
    assert [page.page_number for page in pages] == [1, 3]
    assert "First" in pages[0].text
    assert "Third" in pages[1].text


def test_blank_pdf_raises() -> None:
    pdf_bytes = make_blank_pdf(num_pages=2)
    with pytest.raises(BlankPDFError) as exc_info:
        load_pdf(io.BytesIO(pdf_bytes), file_name="scanned.pdf")

    assert "scanned.pdf" in str(exc_info.value)


def test_corrupted_pdf_raises() -> None:
    with pytest.raises(PDFLoadError) as exc_info:
        load_pdf(io.BytesIO(b"this is not a pdf"), file_name="broken.pdf")

    assert "broken.pdf" in str(exc_info.value)


def test_empty_file_raises() -> None:
    with pytest.raises(PDFLoadError) as exc_info:
        load_pdf(io.BytesIO(b""), file_name="empty.pdf")

    assert "empty.pdf" in str(exc_info.value)


def test_password_pdf_raises() -> None:
    pdf_bytes = make_encrypted_pdf("secret")
    with pytest.raises(PDFLoadError) as exc_info:
        load_pdf(io.BytesIO(pdf_bytes), file_name="locked.pdf")

    message = str(exc_info.value)
    assert "locked.pdf" in message
    assert "password" in message.lower()


def test_load_pdfs_skips_bad_files() -> None:
    good_pdf = make_text_pdf(["Useful page one", "Useful page two"])
    files: list[tuple[str, object]] = [
        ("good.pdf", io.BytesIO(good_pdf)),
        ("broken.pdf", io.BytesIO(b"this is not a pdf")),
        ("blank.pdf", io.BytesIO(make_blank_pdf(num_pages=1))),
    ]

    pages, messages = load_pdfs(files)

    assert len(pages) == 2
    assert [page.file_name for page in pages] == ["good.pdf", "good.pdf"]
    assert [page.page_number for page in pages] == [1, 2]
    assert len(messages) == 2
    assert "broken.pdf" in messages[0]
    assert "blank.pdf" in messages[1]
