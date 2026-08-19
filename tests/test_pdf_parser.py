import fitz
import pytest

from parsers.pdf_parser import parse_pdf, compute_doc_id


@pytest.fixture
def sample_pdf(tmp_path):
    """Builds a tiny real PDF at test time instead of checking in a binary fixture."""
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello world. This is a test PDF page for parsing.")
    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


def test_parse_pdf_extracts_text(sample_pdf):
    parsed = parse_pdf(sample_pdf)
    assert parsed.doc_id
    assert len(parsed.pages) == 1
    assert "Hello world" in parsed.pages[0].text


def test_compute_doc_id_is_stable(sample_pdf):
    id1 = compute_doc_id(sample_pdf)
    id2 = compute_doc_id(sample_pdf)
    assert id1 == id2
    assert len(id1) == 16


def test_parse_pdf_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_pdf("does_not_exist.pdf")
