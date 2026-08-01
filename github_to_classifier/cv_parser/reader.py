import sys


def _read_pdf(path: str) -> str:
    """Extract all text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit(
            "\n[ERROR] pypdf is required to parse PDF CVs.\n"
            "  Install it with:  pip install pypdf\n"
        )
    reader = PdfReader(path)
    pages  = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _read_text(path: str) -> str:
    """Read a plain-text CV (.txt, .md, etc.)."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_cv(path: str) -> str:

    if path.lower().endswith(".pdf"):
        text = _read_pdf(path)
    else:
        text = _read_text(path)

    if not text.strip():
        sys.exit(f"\n[ERROR] Could not extract any text from CV: {path}\n")

    print(f"  CV loaded: {len(text)} characters extracted from '{path}'", flush=True)
    return text
