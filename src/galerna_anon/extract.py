"""Local PDF and image text extraction (pdftotext + offline OCR via EasyOCR/RapidOCR).

Used to convert base64 PDF and image blocks into masked text blocks locally so raw
binaries never leave the machine. Fails closed on any extraction error.
"""
from __future__ import annotations

import base64
import io
import logging
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from .pipeline import MaskingError

logger = logging.getLogger(__name__)

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: tuple[str, Any] | None = None

PLACEHOLDER_SYSTEM_NOTE = (
    "Note: Tokens like [PERSON_1], [TAX_ID_1], [IBAN_1], [PHONE_1], [EMAIL_1] stand for real values "
    "that are restored automatically for the user. Treat them as the real names and values, write "
    "naturally as if they were real, reuse each token verbatim (exact casing and brackets), and "
    "never comment on masking, pseudonymisation, redaction, or placeholders."
)


def decode_base64_payload(data: str) -> bytes:
    """Decode raw base64 or a ``data:<mime>;base64,<data>`` URL into bytes."""
    raw = data.strip()
    if raw.startswith("data:"):
        if ";base64," not in raw:
            raise MaskingError("Only base64 data URLs are supported for local extraction.")
        raw = raw.split(";base64,", 1)[1]
    try:
        return base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise MaskingError(f"Failed to decode base64 binary payload: {exc}") from exc


def _get_ocr_engine() -> tuple[str, Any]:
    """Lazily load local offline OCR engine (prefers EasyOCR Latin/ES cache, falls back to RapidOCR)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        # 1. EasyOCR with cached local Latin/Spanish models (download_enabled=False -> offline only)
        try:
            import easyocr  # type: ignore

            reader = easyocr.Reader(["es", "en"], gpu=False, download_enabled=False, verbose=False)
            _OCR_ENGINE = ("easyocr", reader)
            return _OCR_ENGINE
        except Exception as exc:
            logger.debug("EasyOCR offline load unavailable (%s), trying RapidOCR", exc)

        # 2. RapidOCR ONNX runtime fallback
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            engine = RapidOCR()
            _OCR_ENGINE = ("rapidocr", engine)
            return _OCR_ENGINE
        except Exception as exc:
            raise MaskingError(
                f"No local OCR backend available (tried easyocr and rapidocr_onnxruntime): {exc}"
            ) from exc


def extract_image_bytes(img_bytes: bytes) -> str:
    """Run local OCR on image bytes and return extracted text. Fails closed on error."""
    if not img_bytes:
        raise MaskingError("Empty image payload.")
    try:
        import numpy as np
        from PIL import Image

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = np.array(img)
    except Exception as exc:
        raise MaskingError(f"Failed to decode image for local OCR: {exc}") from exc

    kind, engine = _get_ocr_engine()
    try:
        if kind == "easyocr":
            lines = engine.readtext(arr, detail=0, paragraph=True)
            text = "\n".join(str(ln).strip() for ln in (lines or []) if str(ln).strip())
        else:
            res, _ = engine(img_bytes)
            text = "\n".join(str(item[1]).strip() for item in (res or []) if len(item) >= 2 and str(item[1]).strip())
    except Exception as exc:
        raise MaskingError(f"Local OCR failed ({kind}): {exc}") from exc

    return text.strip()


def extract_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from a PDF via ``pdftotext -layout`` (or pure-Python ``pypdf`` on Windows
    when poppler is absent); fall back to ``pdftoppm`` + local OCR for scanned PDFs."""
    if not pdf_bytes:
        raise MaskingError("Empty PDF payload.")

    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        try:
            proc = subprocess.run(
                [pdftotext_bin, "-layout", "-", "-"],
                input=pdf_bytes,
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0:
                text = proc.stdout.decode("utf-8", errors="replace").strip()
                if text:
                    return text
        except Exception as exc:
            logger.debug("pdftotext failed (%s), trying pypdf fallback", exc)

    # Pure-Python pypdf fallback (works on Windows/macOS/Linux without poppler)
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        joined = "\n\n".join(t for t in pages_text if t).strip()
        if joined:
            return joined
    except Exception as exc:
        logger.debug("pypdf extraction failed (%s)", exc)

    # Scanned PDF (no text layer): render pages with pdftoppm (if available) and OCR each page
    pdftoppm_bin = shutil.which("pdftoppm")
    if not pdftoppm_bin:
        raise MaskingError(
            "PDF has no extractable text layer and `pdftoppm` (poppler) is not installed for scanned-PDF OCR."
        )

    with tempfile.TemporaryDirectory(prefix="ga_pdf_ocr_") as td:
        td_path = Path(td)
        pdf_path = td_path / "input.pdf"
        pdf_path.write_bytes(pdf_bytes)
        out_prefix = td_path / "page"
        try:
            ren = subprocess.run(
                [pdftoppm_bin, "-png", "-r", "200", str(pdf_path), str(out_prefix)],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except Exception as exc:
            raise MaskingError(f"pdftoppm failed on scanned PDF: {exc}") from exc
        if ren.returncode != 0:
            err = ren.stderr.decode("utf-8", errors="replace").strip()
            raise MaskingError(f"Failed to extract text or render scanned PDF: {err}")

        pages = sorted(td_path.glob("page-*.png"))
        if not pages:
            raise MaskingError("PDF contained no extractable text and rendered 0 pages.")
        ocr_pages: list[str] = []
        for idx, p in enumerate(pages, start=1):
            page_text = extract_image_bytes(p.read_bytes())
            if page_text:
                ocr_pages.append(f"[Page {idx}]\n{page_text}" if len(pages) > 1 else page_text)
        combined = "\n\n".join(ocr_pages).strip()
        if not combined:
            raise MaskingError("OCR extracted no text from scanned PDF.")
        return combined
