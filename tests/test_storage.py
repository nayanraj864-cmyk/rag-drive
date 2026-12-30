import sqlite3

import numpy as np
import pytest

from app.processing.models import Chunk
from app.storage.database import Database, DocumentRow
from app.storage.store import Store
from app.storage.vector_store import FaissVectorStore


def document(doc_id="a", token="1"):
    return DocumentRow(doc_id, "local", f"{doc_id}.txt", "", "internal", token)


def chunk(text):
    return Chunk(text, "", 1, text)


def vectors(*positions):
    return np.eye(4, dtype="float32")[list(positions)]


def open_store(tmp_path):
    return Store(Database(tmp_path / "db.sqlite3"), FaissVectorStore(tmp_path / "v.faiss", 4))


def test_replacing_and_deleting_keeps_both_stores_equal(tmp_path):
    store = open_store(tmp_path)
    store.replace_document(document("a"), [chunk("one"), chunk("two")], vectors(0, 1))
    store.replace_document(document("b"), [chunk("three")], vectors(2))
    first_ids = store.vectors.ids()
    store.replace_document(document("a", "2"), [chunk("new")], vectors(3))
    assert store.is_consistent()
    assert store.db.keyword_search('"one"', 5, list(first_ids)) == []
    new_id = max(store.vectors.ids())
    assert new_id not in first_ids  # IDs are never reused
    assert store.vectors.search(vectors(3)[0], 1, [new_id]) == [new_id]
    store.delete_document("a")
    store.delete_document("b")
    assert store.vectors.ids() == set() == store.db.chunk_ids()


def test_data_survives_a_restart(tmp_path):
    store = open_store(tmp_path)
    store.replace_document(document(), [chunk("one")], vectors(0))
    store.vectors.save()
    again = open_store(tmp_path)
    assert again.db.documents() == [document()]
    assert again.vectors.ids() == store.vectors.ids() != set()


@pytest.mark.parametrize("damage", ["crash before saving", "missing", "corrupt"])
def test_a_wrong_vector_file_is_rebuilt_from_sqlite(tmp_path, damage):
    store = open_store(tmp_path)
    store.replace_document(document("a"), [chunk("one")], vectors(0))
    store.vectors.save()
    if damage == "crash before saving":
        store.replace_document(document("b"), [chunk("two")], vectors(1))
    elif damage == "missing":
        (tmp_path / "v.faiss").unlink()
    else:
        (tmp_path / "v.faiss").write_bytes(b"broken")
    again = open_store(tmp_path)
    assert again.is_consistent()
    best = again.vectors.search(vectors(0)[0], 1, list(again.db.chunk_ids()))
    assert again.db.chunks(best)[0].text == "one"


def test_a_failed_write_leaves_the_old_version(tmp_path):
    store = open_store(tmp_path)
    store.replace_document(document(), [chunk("old")], vectors(0))
    with pytest.raises(sqlite3.IntegrityError):
        store.replace_document(document(token="2"), [chunk(None)], vectors(1))
    assert store.db.documents()[0].change_token == "1"
    assert store.db.chunks(list(store.db.chunk_ids()))[0].text == "old"
    assert store.is_consistent()


def test_search_only_returns_allowed_ids(tmp_path):
    store = open_store(tmp_path)
    store.replace_document(document(), [chunk("one"), chunk("one two")], vectors(0, 1))
    first, second = sorted(store.db.chunk_ids())
    assert store.vectors.search(vectors(0)[0], 5, [second]) == [second]
    assert store.db.keyword_search('"one"', 5, [second]) == [second]
    assert store.vectors.search(vectors(0)[0], 5, []) == []


def test_each_chunk_has_all_metadata(tmp_path):
    store = open_store(tmp_path)
    store.replace_document(document(), [chunk("one")], vectors(0))
    with sqlite3.connect(tmp_path / "db.sqlite3") as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(chunk_details)")}
    assert columns >= {"doc_id", "file_name", "folder_path", "source", "page", "content_hash",
                       "access_level", "policy_code", "version", "effective_date"}
