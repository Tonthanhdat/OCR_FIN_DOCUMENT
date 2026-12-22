from __future__ import annotations

import shutil
from pathlib import Path

from .constants import IMAGE_SUFFIXES, PDF_SUFFIXES


def render_inputs(source: Path, target: Path, dpi: int) -> list[Path]:
    target.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in IMAGE_SUFFIXES:
        dest = target / f"page_0001{source.suffix.lower()}"
        shutil.copy2(source, dest)
        return [dest]
    if source.suffix.lower() not in PDF_SUFFIXES:
        raise ValueError(f"Định dạng chưa hỗ trợ: {source.suffix}. Hãy dùng PDF hoặc ảnh.")
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("Thiếu PyMuPDF: cài bằng `python -m pip install pymupdf` để đọc PDF.") from exc
    pages: list[Path] = []
    with fitz.open(source) as pdf:
        for index, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
            dest = target / f"page_{index:04d}.png"
            pix.save(dest)
            pages.append(dest)
    return pages
