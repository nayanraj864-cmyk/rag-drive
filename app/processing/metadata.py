"""Finds the policy code, version and effective date stated in a document."""

import re
from datetime import date, datetime

from app.processing.models import Block, PolicyInfo

CODE = re.compile(r"\b[A-Z]{2,6}-[A-Z]{2,6}-\d{2,5}\b")
_LABELLED_CODE = re.compile(
    r"\b(?:policy|document|sop) (?:code|number|no\.?|id)[:\s]+([A-Z]{2,6}-[A-Z]{2,6}-\d{2,5})\b", re.I
)
_VERSION = re.compile(r"\bversion[:\s]+v?(\d+(?:\.\d+)*)", re.I)
_EFFECTIVE = re.compile(
    r"\beffective(?: date| from)?[:\s]+"
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{1,2} [A-Za-z]+ \d{4}|[A-Za-z]+ \d{1,2},? \d{4})",
    re.I,
)
# 01/04/2026 is read day-first (1 April), the usual order in India.
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y")


def find_policy_info(blocks: list[Block]) -> PolicyInfo:
    """Only the start of the document counts, so that a passing mention of
    another policy's code or version is not mistaken for this document's own."""
    start = "\n".join(block.text for block in blocks[:8])[:1500]
    labelled = _LABELLED_CODE.search(start)
    in_title = CODE.search("\n".join(block.text for block in blocks[:2]))
    code = labelled.group(1).upper() if labelled else in_title.group(0) if in_title else None
    version = _VERSION.search(start)
    effective = _EFFECTIVE.search(start)
    return PolicyInfo(
        code=code,
        version=version.group(1) if version else None,
        effective_date=parse_date(effective.group(1)) if effective else None,
    )


def parse_date(text: str) -> date | None:
    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(text.replace(",", ""), date_format).date()
        except ValueError:
            continue
    return None
