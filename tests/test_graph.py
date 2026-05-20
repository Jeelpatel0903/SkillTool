"""Tests for the code dependency graph (extractor, store, traversal)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from graph.extractor import GraphExtractor
from graph.graph_store import GraphStore, Edge
from graph.traversal import GraphTraversal
from ingestion.models import ChunkMetadata


@pytest.fixture
def metadata():
    return ChunkMetadata(
        repo_id="test-repo",
        file="app/services/user_service.py",
        language="python",
        layer="service",
        technology="python",
        pattern="",
        type="class",
        name="UserService",
        content="class UserService:\n    def get_user(self, id): ...",
        is_interface=False,
        is_test=False,
        start_line=1,
        end_line=10,
        file_hash="abc123",
        dependencies=["UserRepository", "CacheService"],
    )


@pytest.fixture
def graph_store(tmp_path):
    db_path = str(tmp_path / "test_graph.db")
    return GraphStore(db_path)


# ---------------------------------------------------------------------------
# GraphExtractor tests
# ---------------------------------------------------------------------------

class TestGraphExtractor:
    def test_extracts_import_edges_from_dependencies(self, metadata):
        extractor = GraphExtractor()
        edges = extractor.extract_edges(metadata)
        targets = [e.target_name for e in edges]
        assert "UserRepository" in targets
        assert "CacheService" in targets

    def test_edge_fields(self, metadata):
        extractor = GraphExtractor()
        edges = extractor.extract_edges(metadata)
        import_edges = [e for e in edges if e.edge_type == "import"]
        assert len(import_edges) == 2
        for e in import_edges:
            assert e.repo_id == "test-repo"
            assert e.source_name == "UserService"
            assert e.source_file == "app/services/user_service.py"

    def test_filters_noise_words(self):
        extractor = GraphExtractor()
        meta = ChunkMetadata(
            repo_id="r", file="f.py", language="python", layer="service",
            technology="python", pattern="", type="function", name="fn",
            content="def fn(): pass", is_interface=False, is_test=False,
            start_line=1, end_line=3, file_hash="x",
            # These are actual noise words in _NOISE_WORDS
            dependencies=["if", "for", "return", "null", "void"],
        )
        edges = extractor.extract_edges(meta)
        import_targets = [e.target_name for e in edges if e.edge_type == "import"]
        assert "if" not in import_targets
        assert "for" not in import_targets
        assert "return" not in import_targets

    def test_empty_dependencies(self):
        extractor = GraphExtractor()
        meta = ChunkMetadata(
            repo_id="r", file="f.py", language="python", layer="service",
            technology="python", pattern="", type="function", name="fn",
            content="def fn(): pass", is_interface=False, is_test=False,
            start_line=1, end_line=3, file_hash="x", dependencies=[],
        )
        edges = extractor.extract_edges(meta)
        import_edges = [e for e in edges if e.edge_type == "import"]
        assert import_edges == []


# ---------------------------------------------------------------------------
# GraphStore tests
# ---------------------------------------------------------------------------

class TestGraphStore:
    def test_upsert_and_get_callers(self, graph_store):
        edges = [
            Edge(repo_id="r", source_file="a.py", source_name="A", target_name="B", edge_type="import"),
            Edge(repo_id="r", source_file="c.py", source_name="C", target_name="B", edge_type="import"),
        ]
        graph_store.upsert_edges(edges)
        callers = graph_store.get_callers("B", "r")
        # Returns list of dicts with "name" key
        caller_names = {c["name"] for c in callers}
        assert caller_names == {"A", "C"}

    def test_get_dependencies(self, graph_store):
        edges = [
            Edge(repo_id="r", source_file="a.py", source_name="A", target_name="B", edge_type="import"),
            Edge(repo_id="r", source_file="a.py", source_name="A", target_name="C", edge_type="call"),
        ]
        graph_store.upsert_edges(edges)
        deps = graph_store.get_dependencies("A", "r")
        # Returns list of dicts with "target" key
        dep_targets = {d["target"] for d in deps}
        assert dep_targets == {"B", "C"}

    def test_upsert_idempotent(self, graph_store):
        edge = Edge(repo_id="r", source_file="a.py", source_name="A", target_name="B", edge_type="import")
        graph_store.upsert_edges([edge, edge])
        callers = graph_store.get_callers("B", "r")
        assert len(callers) == 1  # Not duplicated
        assert callers[0]["name"] == "A"

    def test_delete_repo(self, graph_store):
        edges = [Edge(repo_id="r", source_file="a.py", source_name="A", target_name="B", edge_type="import")]
        graph_store.upsert_edges(edges)
        graph_store.delete_repo("r")
        assert graph_store.get_callers("B", "r") == []

    def test_repo_isolation(self, graph_store):
        e1 = Edge(repo_id="repo1", source_file="a.py", source_name="A", target_name="B", edge_type="import")
        e2 = Edge(repo_id="repo2", source_file="x.py", source_name="X", target_name="B", edge_type="import")
        graph_store.upsert_edges([e1, e2])
        names_r1 = {c["name"] for c in graph_store.get_callers("B", "repo1")}
        names_r2 = {c["name"] for c in graph_store.get_callers("B", "repo2")}
        assert names_r1 == {"A"}
        assert names_r2 == {"X"}

    def test_get_stats(self, graph_store):
        edges = [
            Edge(repo_id="r", source_file="a.py", source_name="A", target_name="B", edge_type="import"),
            Edge(repo_id="r", source_file="b.py", source_name="B", target_name="C", edge_type="call"),
        ]
        graph_store.upsert_edges(edges)
        stats = graph_store.get_stats("r")
        # GraphStore.get_stats returns {"edges": N}
        assert stats.get("edges") == 2


# ---------------------------------------------------------------------------
# GraphTraversal tests
# ---------------------------------------------------------------------------

class TestGraphTraversal:
    def _setup_graph(self, graph_store):
        """A -> B -> C, D -> B"""
        edges = [
            Edge(repo_id="r", source_file="a.py", source_name="A", target_name="B", edge_type="import"),
            Edge(repo_id="r", source_file="b.py", source_name="B", target_name="C", edge_type="import"),
            Edge(repo_id="r", source_file="d.py", source_name="D", target_name="B", edge_type="import"),
        ]
        graph_store.upsert_edges(edges)
        return graph_store

    def test_find_callers_depth1(self, graph_store):
        self._setup_graph(graph_store)
        traversal = GraphTraversal(graph_store)
        callers = traversal.find_callers("B", "r", depth=1)
        # Returns list of dicts with "name" key
        names = {c["name"] for c in callers}
        assert names == {"A", "D"}

    def test_find_callers_depth2(self, graph_store):
        self._setup_graph(graph_store)
        traversal = GraphTraversal(graph_store)
        callers = traversal.find_callers("C", "r", depth=2)
        names = {c["name"] for c in callers}
        assert "B" in names

    def test_find_dependencies_depth1(self, graph_store):
        self._setup_graph(graph_store)
        traversal = GraphTraversal(graph_store)
        deps = traversal.find_dependencies("A", "r", depth=1)
        # Returns list of dicts with "target" key
        targets = {d["target"] for d in deps}
        assert "B" in targets

    def test_find_dependencies_depth2(self, graph_store):
        self._setup_graph(graph_store)
        traversal = GraphTraversal(graph_store)
        deps = traversal.find_dependencies("A", "r", depth=2)
        targets = {d["target"] for d in deps}
        assert "B" in targets
        assert "C" in targets

    def test_get_impact_set(self, graph_store):
        self._setup_graph(graph_store)
        traversal = GraphTraversal(graph_store)
        impact = traversal.get_impact_set("C", "r")
        names = {c["name"] for c in impact}
        assert "B" in names  # B depends on C, B is impacted

    def test_no_callers_returns_empty(self, graph_store):
        traversal = GraphTraversal(graph_store)
        callers = traversal.find_callers("NonExistent", "r", depth=2)
        assert callers == []

    def test_no_deps_returns_empty(self, graph_store):
        traversal = GraphTraversal(graph_store)
        deps = traversal.find_dependencies("NonExistent", "r", depth=2)
        assert deps == []
