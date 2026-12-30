"""Decides which version of a policy counts as the current one."""

import re
from collections import defaultdict
from datetime import date

from app.storage.database import DocumentRow

_ASKS_FOR_OTHER_VERSION = re.compile(
    r"\bversions?\b|\bv\d+(\.\d+)*\b|\b(19|20)\d\d\b|\bused to\b|"
    r"\b(previous(ly)?|older|old|earlier|former(ly)?|past|superseded|outdated|histor(y|ical)|upcoming|future)\b",
    re.I,
)


def asks_for_other_version(query: str) -> bool:
    """True for "What was the old refund policy?" or "refund policy version 1.0"."""
    return bool(_ASKS_FOR_OTHER_VERSION.search(query))


def version_key(document: DocumentRow) -> tuple:
    numbers = tuple(int(part) for part in document.version.split(".")) if document.version else ()
    return numbers, document.effective_date or date.min


def current_doc_ids(documents: list[DocumentRow], today: date) -> set[str]:
    """For each policy code, the latest version already in effect. Documents
    without a code are always current."""
    current = set()
    by_code: dict[str, list[DocumentRow]] = defaultdict(list)
    for document in documents:
        if document.policy_code:
            by_code[document.policy_code].append(document)
        else:
            current.add(document.doc_id)
    for versions in by_code.values():
        in_effect = [d for d in versions if d.effective_date is None or d.effective_date <= today]
        if in_effect:
            latest = max(map(version_key, in_effect))
            current |= {d.doc_id for d in in_effect if version_key(d) == latest}
    return current
