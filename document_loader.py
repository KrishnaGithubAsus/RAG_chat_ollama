"""
document_loader.py
------------------
Loads PDF and TXT files and extracts clean page-level text along with
source metadata (filename, page number) for citation tracking in RAG.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import List
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


@dataclass
class DocumentPage:
    """Represents one extracted page (or entire TXT file) with citation metadata."""

    text: str
    source: str       # File name (e.g., "handbook.pdf")
    file_path: str    # Full resolved path
    page: int         # 1-based page number
    total_pages: int  # Total pages in the document
    file_type: str    # "pdf" or "txt"


def _clean_text(raw_text: str) -> str:
    """Normalizes whitespace while preserving paragraph structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ consecutive newlines into a clean paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse runs of spaces/tabs on a single line
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def load_txt(path: Path) -> List[DocumentPage]:
    """Reads a UTF-8 TXT file as a single DocumentPage."""
    raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    cleaned = _clean_text(raw_text)
    if not cleaned:
        raise ValueError(f"Text file '{path.name}' is empty.")

    return [
        DocumentPage(
            text=cleaned,
            source=path.name,
            file_path=str(path),
            page=1,
            total_pages=1,
            file_type="txt",
        )
    ]


def load_pdf(path: Path) -> List[DocumentPage]:
    """
    Extracts text page-by-page from a PDF using pypdf.
    Keeping per-page boundaries lets our RAG chatbot cite exact page numbers.
    """
    pages: List[DocumentPage] = []

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"PDF '{path.name}' has 0 pages.")

    for page_index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append(
                DocumentPage(
                    text=cleaned,
                    source=path.name,
                    file_path=str(path),
                    page=page_index,
                    total_pages=total_pages,
                    file_type="pdf",
                )
            )

    if not pages:
        raise ValueError(
            f"No extractable text found in '{path.name}'. "
            "If this is a scanned image PDF, OCR would be needed first."
        )

    return pages


def load_document(file_path: str) -> List[DocumentPage]:
    """
    Loads a .pdf or .txt file into a list of DocumentPage objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is unsupported or no text is found.
    """
    cleaned_input = file_path.strip().strip('"').strip("'")
    path = Path(cleaned_input).expanduser().resolve()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return load_pdf(path)
    return load_txt(path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python document_loader.py <path-to-pdf-or-txt>")
        sys.exit(0)

    extracted = load_document(sys.argv[1])
    print(f"Loaded '{extracted[0].source}' ({extracted[0].file_type.upper()}), "
          f"{len(extracted)} non-empty page(s) out of {extracted[0].total_pages}.\n")
    for p in extracted:
        preview = p.text[:220].replace("\n", " ")
        print(f"--- Page {p.page}/{p.total_pages} ({len(p.text)} chars) ---")
        print(f"{preview}...\n")
