"""
Resume PDF Text Extractor.
Extracts raw text from resume PDFs using pypdf.
"""

import logging
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


def extract_text(pdf_path: str | Path) -> str:
    """
    Extract all text from a PDF resume.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Raw text content from all pages.

    Raises:
        FileNotFoundError: If the PDF doesn't exist.
        ValueError: If no text could be extracted (likely a scanned image).
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Resume not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    logger.info("Reading %d pages from: %s", len(reader.pages), pdf_path.name)

    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
            logger.debug("Page %d: %d chars", i + 1, len(text))
        else:
            logger.warning("Page %d: no text extracted (may be scanned)", i + 1)

    full_text = "\n\n".join(pages)

    if not full_text.strip():
        raise ValueError(
            f"No text extracted from {pdf_path.name}. "
            "The PDF might be a scanned image. "
            "Try converting it to text first using OCR."
        )

    logger.info("Total extracted: %d chars from %d pages", len(full_text), len(pages))
    return full_text


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pdf_extractor.py <resume.pdf>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text = extract_text(sys.argv[1])
    print(text[:2000])
    print(f"\n... ({len(text)} total chars)")
