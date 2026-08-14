"""Tests for receipt.py's file handling (save/hash/content-block building)
-- no network call, no LLM call, all local file operations.
"""
import pytest

from expense_agent import receipt


@pytest.fixture
def receipts_dir(tmp_path, monkeypatch):
    path = tmp_path / "test_receipts"
    monkeypatch.setattr(receipt, "RECEIPTS_DIR", path)
    return path


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-1.4 fake pdf content for testing")
    return path


def test_save_receipt_copies_into_receipts_dir(receipts_dir, sample_pdf):
    dest = receipt.save_receipt("exp123", str(sample_pdf))
    assert dest.exists()
    assert dest.parent == receipts_dir
    assert dest.name == "exp123.pdf"
    assert dest.read_bytes() == sample_pdf.read_bytes()


def test_compute_hash_is_deterministic(sample_pdf):
    h1 = receipt.compute_hash(sample_pdf)
    h2 = receipt.compute_hash(sample_pdf)
    assert h1 == h2
    assert len(h1) == 64  # sha-256 hex digest length


def test_compute_hash_differs_for_different_content(tmp_path):
    a = tmp_path / "a.pdf"
    b = tmp_path / "b.pdf"
    a.write_bytes(b"content A")
    b.write_bytes(b"content B")
    assert receipt.compute_hash(a) != receipt.compute_hash(b)


def test_compute_hash_matches_for_identical_content_different_names(tmp_path):
    """The whole basis of hash-based dedup: the same bytes hash the same,
    regardless of filename -- confirms uploading the same receipt twice
    under different names still gets caught."""
    a = tmp_path / "receipt_copy1.pdf"
    b = tmp_path / "receipt_copy2.pdf"
    a.write_bytes(b"identical content")
    b.write_bytes(b"identical content")
    assert receipt.compute_hash(a) == receipt.compute_hash(b)


def test_build_content_block_pdf_uses_document_type(sample_pdf):
    block = receipt.build_content_block(sample_pdf)
    assert block["type"] == "document"
    assert block["source"]["media_type"] == "application/pdf"
    assert block["source"]["type"] == "base64"


def test_build_content_block_image_uses_image_type(tmp_path):
    img = tmp_path / "receipt.png"
    img.write_bytes(b"fake png bytes")
    block = receipt.build_content_block(img)
    assert block["type"] == "image"
    assert block["source"]["media_type"] == "image/png"


def test_build_content_block_encodes_base64_correctly(sample_pdf):
    import base64
    block = receipt.build_content_block(sample_pdf)
    decoded = base64.standard_b64decode(block["source"]["data"])
    assert decoded == sample_pdf.read_bytes()
