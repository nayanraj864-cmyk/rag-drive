"""Extracts headings, text and table rows from PDF, DOCX and TXT files."""

import io
import re
from collections import Counter

import docx
import pymupdf
import pytesseract
from docx.table import Table
from PIL import Image

from app.processing.models import Block, SkipFile
from app.processing.tables import clean_cells, rows_to_text

OCR_DPI = 300
MARGIN = 0.06  # page headers and footers sit in the outer 6% of a page
_LIST_ITEM = re.compile(r"^(\d+[.)]|[-*•])\s+")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]")


def extract(data: bytes, kind: str | None) -> list[Block]:
    """Return the file's blocks. Raises SkipFile if there is nothing usable."""
    extractors = {"pdf": extract_pdf, "docx": extract_docx, "txt": extract_txt}
    if kind not in extractors:
        raise SkipFile("unsupported file type")
    if not data:
        raise SkipFile("empty file")
    blocks = [
        Block(block.kind, text, block.page)
        for block in extractors[kind](data)
        if (text := clean(block.text))
    ]
    if not blocks:
        raise SkipFile("no readable text")
    return blocks


def clean(text: str) -> str:
    return " ".join(_CONTROL_CHARS.sub("", text).split())


# ---------- TXT ----------

def decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            break  # binary data, not text
        return text
    raise SkipFile("corrupt file: not readable as text")


def extract_txt(data: bytes) -> list[Block]:
    return lines_to_blocks(decode(data).splitlines())


def lines_to_blocks(lines: list[str], page: int = 1) -> list[Block]:
    """Used for plain text and OCR, where nothing marks the headings."""
    lines = [line.strip() for line in lines if line.strip()]
    blocks = []
    for number, line in enumerate(lines):
        if line.startswith("#"):
            blocks.append(Block("heading", line.lstrip("# "), page))
        elif number == 0 and len(lines) > 1 and len(line) <= 100 and not line.endswith("."):
            blocks.append(Block("title", line, page))
        else:
            blocks.append(Block("text", line, page))
    return blocks


# ---------- DOCX ----------

def extract_docx(data: bytes) -> list[Block]:
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as error:  # python-docx raises many types for damaged files
        raise SkipFile("corrupt or locked Word file") from error

    blocks = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            blocks += [Block("row", line) for line in rows_to_text(_docx_rows(item))[1]]
            continue
        style = (item.style.name or "").lower() if item.style else ""
        kind = "title" if style == "title" else "heading" if style.startswith("heading") else "text"
        blocks.append(Block(kind, item.text))
    return blocks


def _docx_rows(table: Table) -> list[list[str]]:
    rows = []
    for row in table.rows:
        cells, previous = [], None
        for cell in row.cells:
            # A merged cell is returned once per column it covers: keep the first.
            cells.append("" if cell._tc is previous else cell.text)
            previous = cell._tc
        if any(cells := clean_cells(cells)):
            rows.append(cells)
    return rows


# ---------- PDF ----------

def extract_pdf(data: bytes) -> list[Block]:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:  # PyMuPDF raises several types for damaged files
        raise SkipFile("corrupt PDF") from error
    with document:
        if document.needs_pass:
            raise SkipFile("password-protected PDF")
        if document.page_count == 0:
            raise SkipFile("corrupt PDF: it has no pages")
        return _pdf_blocks(document)


def _pdf_blocks(document: pymupdf.Document) -> list[Block]:
    pages = [_page_lines(page) for page in document]
    body_size = _body_font_size(pages)
    blocks: list[Block] = []
    open_header = None  # header of a table that reached the end of the previous page

    for page, lines in zip(document, pages):
        height = page.rect.height
        lines = [line for line in lines if not _is_margin(line, height, body_size)]
        if not lines:
            open_header = None
            if page.get_images() or page.get_drawings():
                blocks += lines_to_blocks(ocr(page).splitlines(), page.number + 1)
            continue

        items = _tables_and_lines(page, lines)
        for position, (_, item) in enumerate(items):
            if isinstance(item, list):  # a table
                continues = position == 0 and open_header and len(open_header) == len(item[0])
                open_header, texts = rows_to_text(item, open_header if continues else None)
                blocks += [Block("row", text, page.number + 1) for text in texts]
            else:
                open_header = None
                blocks.append(_line_block(item, body_size, page.number + 1, blocks))
    return _join_lines(blocks)


def _page_lines(page: pymupdf.Page) -> list[dict]:
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                size = max(span["size"] for span in line["spans"])
                lines.append({"text": text, "size": size, "bbox": line["bbox"]})
    return lines


def _body_font_size(pages: list[list[dict]]) -> float:
    """The font size that covers the most characters."""
    sizes = Counter()
    for line in (line for page in pages for line in page):
        sizes[round(line["size"], 1)] += len(line["text"])
    return sizes.most_common(1)[0][0] if sizes else 0


def _is_margin(line: dict, height: float, body_size: float) -> bool:
    """True for running headers and footers, which would pollute the chunks."""
    top, bottom = line["bbox"][1], line["bbox"][3]
    in_margin = bottom < height * MARGIN or top > height * (1 - MARGIN)
    return in_margin and (line["size"] < body_size or bool(re.fullmatch(r"(Page )?\d+( of \d+)?", line["text"])))


def _tables_and_lines(page: pymupdf.Page, lines: list[dict]) -> list[tuple[float, dict | list]]:
    """Tables and the lines outside them, from top to bottom."""
    items = []
    boxes = []
    for table in page.find_tables().tables:
        rows = [cells for row in table.extract() if any(cells := clean_cells(row))]
        if rows and len(rows[0]) > 1:
            boxes.append(pymupdf.Rect(table.bbox))
            items.append((table.bbox[1], rows))
    for line in lines:
        x0, y0, x1, y1 = line["bbox"]
        middle = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if not any(middle in box for box in boxes):
            items.append((y0, line))
    return sorted(items, key=lambda item: item[0])


def _line_block(line: dict, body_size: float, page: int, earlier: list[Block]) -> Block:
    if line["size"] <= body_size * 1.15 or len(line["text"]) > 150:
        return Block("text", line["text"], page)
    return Block("heading" if earlier else "title", line["text"], page)


def _join_lines(blocks: list[Block]) -> list[Block]:
    """Join the lines of a paragraph. List items stay on their own line."""
    joined: list[Block] = []
    for block in blocks:
        last = joined[-1] if joined else None
        if last and last.kind == block.kind == "text" and last.page == block.page \
                and not _LIST_ITEM.match(block.text):
            space = "" if last.text.endswith("-") else " "
            joined[-1] = Block("text", last.text + space + block.text, last.page)
        else:
            joined.append(block)
    return joined


def ocr(page: pymupdf.Page) -> str:
    pixels = page.get_pixmap(dpi=OCR_DPI)
    image = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
    return pytesseract.image_to_string(image)
