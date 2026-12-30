import io

import docx
import pymupdf
import pytest

from app.processing.chunk import Chunker
from app.processing.extract import extract
from app.processing.metadata import find_policy_info
from app.processing.models import Block, SkipFile
from tests.conftest import SAMPLE


def texts(blocks):
    return [block.text for block in blocks]


def make_pdf(draw) -> bytes:
    document = pymupdf.open()
    draw(document)
    return document.tobytes()


def draw_table(page, top, rows):
    widths, height = [150, 150], 20
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            box = pymupdf.Rect(50 + c * 150, top + r * height, 50 + c * 150 + widths[c], top + (r + 1) * height)
            page.draw_rect(box)
            page.insert_text((box.x0 + 4, box.y1 - 6), cell, fontsize=10)


@pytest.mark.parametrize(
    "name, reason",
    [("Empty_Notes.txt", "empty"), ("Corrupt_Report.pdf", "corrupt"), ("Board_Minutes_Locked.pdf", "password")],
)
def test_bad_files_are_skipped_with_a_reason(name, reason):
    path = SAMPLE / "drive_upload/Edge_Cases" / name
    with pytest.raises(SkipFile, match=reason):
        extract(path.read_bytes(), path.suffix[1:])


@pytest.mark.parametrize("data, kind", [(b"not a zip", "docx"), (b"\x00\x01\x02", "txt"), (b" \n ", "txt"), (b"x", None)])
def test_other_unusable_content_is_skipped(data, kind):
    with pytest.raises(SkipFile):
        extract(data, kind)


def test_text_encodings():
    assert texts(extract("Café £2".encode(), "txt")) == ["Café £2"]
    assert texts(extract("Café £2".encode("cp1252"), "txt")) == ["Café £2"]
    assert texts(extract("\ufeffCafé".encode(), "txt")) == ["Café"]


def test_scanned_pdf_is_read_with_ocr():
    blocks = extract((SAMPLE / "drive_upload/Edge_Cases/Vendor_Agreement_Scanned.pdf").read_bytes(), "pdf")
    assert "45 days from invoice date" in " ".join(texts(blocks))


def test_docx_rows_carry_column_names_and_merged_cells_appear_once():
    document = docx.Document()
    table = document.add_table(rows=2, cols=3)
    for cell, text in zip(table._cells, ["Type", "Earned", "Note", "Intern", "6", ""]):
        cell.text = text
    table.cell(1, 1).merge(table.cell(1, 2))
    buffer = io.BytesIO()
    document.save(buffer)
    assert texts(extract(buffer.getvalue(), "docx")) == ["Type: Intern; Earned: 6"]


@pytest.mark.parametrize("repeat_header", [True, False])
def test_table_that_continues_on_the_next_page(repeat_header):
    header = ["Grade", "Hotel"]

    def draw(document):
        draw_table(document.new_page(), 700, [header, ["G1", "100"], ["G2", "200"]])
        draw_table(document.new_page(), 60, ([header] if repeat_header else []) + [["G3", "300"], ["G4", "400"]])

    blocks = extract(make_pdf(draw), "pdf")
    assert [(block.text, block.page) for block in blocks] == [
        ("Grade: G1; Hotel: 100", 1), ("Grade: G2; Hotel: 200", 1),
        ("Grade: G3; Hotel: 300", 2), ("Grade: G4; Hotel: 400", 2),
    ]


def test_a_new_table_after_a_heading_keeps_its_own_header():
    def draw(document):
        draw_table(document.new_page(), 700, [["Grade", "Hotel"], ["G1", "100"]])
        page = document.new_page()
        page.insert_text((50, 80), "Office opening hours are listed here.", fontsize=10)
        draw_table(page, 120, [["City", "Hours"], ["Pune", "9 to 5"]])

    assert "City: Pune; Hours: 9 to 5" in texts(extract(make_pdf(draw), "pdf"))


def test_page_headers_and_footers_are_removed():
    blocks = extract((SAMPLE / "drive_upload/HR/Employee_Handbook.pdf").read_bytes(), "pdf")
    assert not any("(fictional)" in text or text.startswith("Page ") for text in texts(blocks))


def test_policy_details():
    info = find_policy_info(extract((SAMPLE / "drive_upload/Policies/Refund_Policy.pdf").read_bytes(), "pdf"))
    assert (info.code, info.version, info.effective_date.isoformat()) == ("POL-REF-002", "2.0", "2026-04-01")


def test_mentioning_another_policy_does_not_give_a_document_its_code():
    blocks = [Block("title", "Travel guide"), Block("text", "Welcome."), Block("text", "See SOP-SEC-014 for laptops.")]
    assert find_policy_info(blocks).code is None


def test_long_text_is_split_within_both_limits_and_overlaps(embedder):
    chunker = Chunker(embedder.count_tokens, embedder.max_tokens, words=200, overlap=30)
    sentences = [f"Rule number {i} covers reimbursement of miscellaneous expenses." for i in range(100)]
    chunks = chunker.split([Block("title", "Rules"), Block("text", " ".join(sentences))])
    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk.text.split()) <= 200
        assert embedder.count_tokens(chunk.search_text) <= 256
    assert chunks[1].text.splitlines()[0] in chunks[0].text
    assert all(any(sentence in chunk.text for chunk in chunks) for sentence in sentences)


def test_text_without_spaces_or_sentences_is_never_cut_off(embedder):
    chunker = Chunker(embedder.count_tokens, embedder.max_tokens)
    text = "x9-" * 1000
    chunks = chunker.split([Block("text", text)])
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(embedder.count_tokens(chunk.search_text) <= 256 for chunk in chunks)


def test_list_numbers_stay_with_their_text(embedder):
    chunker = Chunker(embedder.count_tokens, embedder.max_tokens)
    chunk = chunker.split([Block("text", "1. Report it."), Block("text", "12. File a report.")])[0]
    assert chunk.text == "1. Report it.\n12. File a report."
