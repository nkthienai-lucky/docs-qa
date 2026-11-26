from contextlib import contextmanager
from types import SimpleNamespace

from docsqa.store import VectorStore


class FakeConnection:
    def __init__(self):
        self.statements = []

    @contextmanager
    def transaction(self):
        yield

    def execute(self, statement, params=None):
        self.statements.append(statement)
        return SimpleNamespace(fetchall=list)


def test_unfiltered_vector_search_sets_ef_search_to_requested_k() -> None:
    connection = FakeConnection()
    store = VectorStore.__new__(VectorStore)
    store._lock = __import__("threading").RLock()
    store._conn = connection
    store.embedder_meta = SimpleNamespace(dim=2)
    store._connect = lambda: connection

    store.search_vector([1.0, 0.0], k=50)

    assert any("hnsw.ef_search" in statement for statement in connection.statements)
