from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event, RLock
from types import SimpleNamespace

import psycopg
import pytest

from docsqa.store import EmbedderMeta, VectorStore


class ObservedLock:
    def __init__(self):
        self.lock = RLock()
        self.attempted = Event()

    def __enter__(self):
        self.attempted.set()
        self.lock.acquire()

    def __exit__(self, *args):
        self.lock.release()


class Connection:
    closed = False
    broken = False

    def __init__(self):
        self.active = False
        self.commands = []
        self.entered = Event()
        self.release = Event()
        self.block = False
        self.failure = None

    @contextmanager
    def transaction(self):
        assert not self.active, "operations shared a transaction"
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def execute(self, sql, params=None):
        assert self.active, "read escaped operation transaction"
        self.commands.append((sql, params))
        if self.block:
            self.entered.set()
            assert self.release.wait(5)
        if self.failure:
            raise self.failure
        return SimpleNamespace(fetchall=list)

    def close(self):
        assert not self.active, "closed an active operation"
        self.closed = True


def make_store(conn):
    store = VectorStore("unused", EmbedderMeta("test", "test", 3))
    store._conn = conn
    return store


@pytest.mark.parametrize("operation", ["all_chunks", "list_documents"])
def test_reads_are_transactional(operation):
    conn = Connection()
    assert getattr(make_store(conn), operation)() == []
    assert not conn.active


@pytest.mark.parametrize("operation", ["list_documents", "close", "_connection"])
def test_full_operation_excludes_other_operations(operation):
    conn = Connection()
    conn.block = True
    store = make_store(conn)
    lock = ObservedLock()
    store._lock = lock
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(store.delete_document, "a")
        try:
            assert conn.entered.wait(5)
            lock.attempted.clear()
            second = pool.submit(getattr(store, operation))
            assert lock.attempted.wait(5), "operation did not acquire store lock"
            assert not second.done()
            assert len(conn.commands) == 1
        finally:
            conn.release.set()
        first.result(timeout=5)
        second.result(timeout=5)


def test_failed_write_is_discarded_without_retry(monkeypatch):
    conn = Connection()
    conn.failure = psycopg.OperationalError("lost connection during write")
    store = make_store(conn)
    replacement = Connection()
    calls = []
    monkeypatch.setattr("docsqa.store.psycopg.connect", lambda *a, **k: calls.append(1) or replacement)
    with pytest.raises(psycopg.OperationalError, match="lost connection"):
        store.delete_document("a")
    assert len(conn.commands) == 1
    assert calls == []
    assert conn.closed
    assert store._conn is None
    assert store.list_documents() == []
    assert calls == [1]


@pytest.mark.parametrize("state", ["closed", "broken"])
def test_unusable_cached_connection_is_replaced(monkeypatch, state):
    conn = Connection()
    setattr(conn, state, True)
    replacement = Connection()
    monkeypatch.setattr("docsqa.store.psycopg.connect", lambda *a, **k: replacement)
    store = make_store(conn)
    assert store._connection() is replacement
    assert conn.closed


def test_snapshot_uses_one_repeatable_read_transaction():
    conn = Connection()
    store = make_store(conn)
    assert store.bm25_snapshot(["a"]) == ([], ())
    assert "REPEATABLE READ" in conn.commands[0][0]
    assert len(conn.commands) == 3
    assert all(params == {"doc_ids": ["a"]} for _, params in conn.commands[1:])
    assert not conn.active


def test_connection_creation_is_serialized(monkeypatch):
    entered, release = Event(), Event()
    conn = Connection()
    calls = []

    def connect(*args, **kwargs):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return conn

    monkeypatch.setattr("docsqa.store.psycopg.connect", connect)
    store = make_store(None)
    lock = ObservedLock()
    store._lock = lock
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(store._connection)
        try:
            assert entered.wait(5)
            lock.attempted.clear()
            second = pool.submit(store._connection)
            assert lock.attempted.wait(5)
            assert not second.done()
        finally:
            release.set()
        assert first.result(timeout=5) is conn
        assert second.result(timeout=5) is conn
    assert calls == [1]


def test_commit_failure_discards_connection_without_replaying_write():
    class CommitFailure(Connection):
        @contextmanager
        def transaction(self):
            with super().transaction():
                yield
            raise psycopg.OperationalError("commit outcome unknown")

    conn = CommitFailure()
    store = make_store(conn)
    with pytest.raises(psycopg.OperationalError, match="commit outcome unknown"):
        store.delete_document("a")
    # One delete transaction (chunks, document, corpus version bump), never replayed.
    statements = [sql for sql, _ in conn.commands]
    assert len(statements) == 3
    assert sum("DELETE FROM documents" in sql for sql in statements) == 1
    assert "corpus_version" in statements[-1]
    assert conn.closed
    assert store._conn is None


def test_statement_error_rolls_back_read_and_keeps_usable_session():
    conn = Connection()
    conn.failure = psycopg.errors.UndefinedTable("missing table")
    store = make_store(conn)
    with pytest.raises(psycopg.errors.UndefinedTable):
        store.list_documents()
    assert not conn.active
    assert store._conn is conn
    conn.failure = None
    assert store.list_documents() == []


def test_snapshot_keeps_signature_at_chunk_read_version():
    class VersionedConnection(Connection):
        def __init__(self):
            super().__init__()
            self.version = 1
            self.snapshot_version = None

        def execute(self, sql, params=None):
            super().execute(sql, params)
            if "REPEATABLE READ" in sql:
                self.snapshot_version = self.version
            version = self.snapshot_version or self.version
            if "FROM chunks" in sql:
                # Simulate an external writer committing between our SELECTs.
                self.version = 2
                rows = [("a:0", "a", f"version {version}", 1, 1, None, 0)]
            elif "FROM documents" in sql:
                rows = [("a", version)]
            else:
                rows = []
            return SimpleNamespace(fetchall=lambda: rows)

    conn = VersionedConnection()
    chunks, signature = make_store(conn).bm25_snapshot()
    assert chunks[0].text == "version 1"
    assert signature == (("a", 1),)
    assert conn.version == 2
