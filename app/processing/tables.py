"""Turns table rows into sentences that carry their column names."""

Row = list[str]


def clean_cells(row: list[str | None]) -> Row:
    return [" ".join((cell or "").split()) for cell in row]


def row_to_text(header: Row, row: Row) -> str:
    parts = []
    for number, cell in enumerate(row, 1):
        if cell:
            name = header[number - 1] if number <= len(header) else ""
            parts.append(f"{name or f'Column {number}'}: {cell}")
    return "; ".join(parts)


def rows_to_text(rows: list[Row], header: Row | None = None) -> tuple[Row, list[str]]:
    """Convert a table. Returns the header used and one text line per data row.

    Pass the previous page's `header` when the table continues from that page:
    a repeated header row is dropped, otherwise the first row is treated as data.
    """
    if header is None:
        if len(rows) == 1:
            return rows[0], [" | ".join(cell for cell in rows[0] if cell)]
        header, rows = rows[0], rows[1:]
    elif rows and rows[0] == header:
        rows = rows[1:]
    lines = [row_to_text(header, row) for row in rows]
    return header, [line for line in lines if line]
