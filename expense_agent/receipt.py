"""Save an uploaded receipt file, hash it for duplicate detection, and
build the multimodal content block Claude needs to read it directly --
verified empirically that `ChatAnthropic.with_structured_output(...)`
accepts a `HumanMessage` whose content is a receipt document/image block
plus a text instruction, and correctly extracts amount/category/
description straight from a PDF, no OCR library involved.

PDFs use Anthropic's "document" content-block type; anything else
(png/jpg/etc.) uses "image" -- both take the same base64-encoded
`source` shape, just a different `type` label.
"""
import base64
import hashlib
import mimetypes
from pathlib import Path

RECEIPTS_DIR = Path(__file__).parent / "receipts"


def save_receipt(expense_id: str, source_path: str) -> Path:
    """Copies the uploaded file into this project's own receipts/ folder,
    named by expense_id so it's easy to find later -- the original upload
    path (e.g. a browser's temp file) isn't something we can rely on
    still existing after this run."""
    RECEIPTS_DIR.mkdir(exist_ok=True)
    source = Path(source_path)
    dest = RECEIPTS_DIR / f"{expense_id}{source.suffix}"
    dest.write_bytes(source.read_bytes())
    return dest


def compute_hash(path: Path) -> str:
    """SHA-256 of the file's bytes -- used to catch the exact same receipt
    file being uploaded twice, independent of amount/category/day (unlike
    db.find_recent_duplicate, which only catches same-day/same-amount/
    same-category matches)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_content_block(path: Path) -> dict:
    """The multimodal block Claude needs to read this file directly."""
    mime_type, _ = mimetypes.guess_type(str(path))
    mime_type = mime_type or "application/octet-stream"
    data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
    block_type = "document" if mime_type == "application/pdf" else "image"
    return {"type": block_type, "source": {"type": "base64", "media_type": mime_type, "data": data}}
