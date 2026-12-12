"""Integration tests for the model-free Python Store extension."""
import importlib.util
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
class StoreRetrievalTest(unittest.TestCase):
    def setUp(self):
        from memoryh_store import Store

        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = Store(root.name)
        self.addCleanup(self.store.close)
        self.store.apply(
            [
                ("a", "note.a", "local", "first needle", None),
                ("b", "note.b", "local", "second needle", None),
                ("c", "blue.c", "local", "third needle", None),
                ("d", "blue.d", "local", "fourth needle", None),
            ],
            [[1, 0], [0, 1], [1, 0], [0, 1]],
            metadata=[None, None, {"namespace": "blue", "tags": ["x", "y"]},
                      {"namespace": "blue", "tags": ["x"]}],
        )

    def test_selected_method_returns_only_top_k_and_diagnostics_are_unchanged(self):
        queries = [("", [1, 0])]
        rows = self.store.retrieve(queries, top_k=1)
        self.assertEqual(rows, [dict(id="a", key="note.a", source="local", body="first needle",
                                     revision=1, supersedes=None, metadata=None)])
        full = self.store.search(queries, 1, 2)
        self.assertEqual(full[0][3], ["a", "b"])
        self.assertEqual(self.store.retrieve(queries, top_k=0), [])
        tree = self.store.retrieve(queries, 1, method="tree",
                                   prefixes=[[("notes", "note")]])
        self.assertEqual(tree, rows)
        self.assertEqual([r["id"] for r in self.store.retrieve(
            [("second", None)], method="keywords")], ["b"])

    def test_scope_and_version_provenance(self):
        self.store.apply([("c2", "blue.c", "updated", "new needle", "c")], [[1, 0]],
                         metadata=[{"namespace": "blue", "tags": ["x", "y"]}])
        for method in ("keywords", "flat", "tree"):
            rows = self.store.retrieve_filtered(
                [("needle", [0, 1])], method=method, namespace="blue", tags=["x", "y"])
            self.assertEqual([r["id"] for r in rows], ["c2"])
            self.assertEqual(rows[0]["supersedes"], "c")
            self.assertEqual(rows[0]["revision"], 2)
            self.assertEqual(rows[0]["metadata"]["tags"], ["x", "y"])

    def test_invalid_queries_and_closed_store(self):
        for args, kwargs in [([], {}), ([("", [1])], {}),
                             ([("x", None)], {"method": "typo"})]:
            with self.assertRaises(ValueError):
                self.store.retrieve(args, **kwargs)
        self.store.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.store.retrieve([("x", None)])

    def test_compact_writes_and_explicit_compaction(self):
        from memoryh_store import Store

        self.assertEqual(self.store.compact_sealed_vectors()["compacted_vectors"], 0)
        self.assertEqual(self.store.compact_vectors()["compacted_vectors"], 4)
        self.assertEqual(self.store.compact_vectors()["compacted_segments"], 0)
        self.assertEqual(self.store.retrieve([("", [1, 0])], 1)[0]["id"], "a")
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(ValueError, "vector_storage"):
                Store(path, vector_storage="invalid")
            compact = Store(path, vector_storage="compact_sq8")
            try:
                compact.apply([("x", "k", "", "compact", None)], [[1.] * 256])
                self.assertEqual(compact.compact_vectors()["compacted_vectors"], 0)
            finally:
                compact.close()
