import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.llm_routing import needs_bundled_splitter, routing_manifest


class GenerationRoutingTest(unittest.TestCase):
    def test_reasoner_keeps_local_service_and_manifest_excludes_credentials(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(needs_bundled_splitter())
            self.assertEqual(routing_manifest(), {})
            os.environ.update(MEMORYH_REASONER_BASE_URL="https://proxy.example/v1",
                              MEMORYH_REASONER_MODEL="reasoner")
            self.assertTrue(needs_bundled_splitter())
            manifest = routing_manifest()
            os.environ["MEMORYH_REASONER_API_KEY"] = "fixture"
            os.environ["MEMORYH_REASONER_HEADERS"] = '{"x-key":"fixture"}'
            self.assertEqual(routing_manifest(), manifest)
            os.environ["MEMORYH_INVENTORY_BASE_URL"] = "https://inventory.example/v1"
            os.environ["MEMORYH_DISTILL_BASE_URL"] = "https://distill.example/v1"
            self.assertFalse(needs_bundled_splitter())
            self.assertNotEqual(routing_manifest(), manifest)

    @unittest.skipUnless(os.environ.get("MEMORYH_TEST_GGML_DIR"),
                         "requires the engine Python extension and local models")
    def test_python_callbacks_with_native_retraction_and_as_of_search(self):
        from memoryh_store import MemoryEngine

        root = Path(__file__).resolve().parents[1] / "target"
        generated = threading.Event()

        def plan(request):
            self.assertEqual(request["role"], "plan")
            self.assertGreater(request["timeout_s"], 0)
            return {"intent": "lookup", "keywords": ["tea", "coffee"],
                    "subquestions": [], "bridge_needed": False}

        def distill(request):
            self.assertEqual(request["role"], "distill")
            generated.set()
            return {key: [] for key in request["schema"]["properties"]}

        ggml = os.environ["MEMORYH_TEST_GGML_DIR"]
        env = {k: v for k, v in os.environ.items() if not k.startswith("MEMORYH_")}
        env.update(MEMORYH_ENCODER_MPS_DIR=ggml, MEMORYH_YUANBAO_MPS_DIR=ggml,
                   MEMORYH_ENCODER_INSTANCES="1")
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, env, clear=True):
            store = MemoryEngine(path, root / "memoryh-models/qwen", root / "memoryh-models/yuanbao",
                              root / "ort-cpu/build/Release/libonnxruntime.1.32.0.dylib",
                              callbacks={"plan": ("remote_api", plan), "distill": ("remote_api", distill)})
            try:
                store.apply([("a", "D0:1", "2025-01-01", "user: My favorite drink was tea.", None),
                             ("b", "D1:1", "2025-08-01", "user: My favorite drink is coffee.", None)])
                def search():
                    return store.search("Which drink is my favorite?", 5, question_date="2025-02-01")
                self.assertEqual([row[0] for row in search()], ["a"])
                self.assertTrue(generated.wait(8))
                store.retract("D0:1", "a")
                self.assertEqual(search(), [])
            finally:
                store.close()


class HostInferenceTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MEMORYH_TEST_GGML_DIR"), "requires the Python extension and tokenizers")
    def test_engine_compacts_existing_vectors_and_reopens_with_compact_writes(self):
        from memoryh_store import MemoryEngine

        assets = Path(os.environ["MEMORYH_TEST_GGML_DIR"])
        callbacks = {
            "embedding": ("remote_api", lambda req: [[1.] + [0.] * 1023 for _ in req["texts"]]),
            "rerank": ("remote_api", lambda req: [1.] * len(req["pairs"])),
            "plan": ("remote_api", lambda req: {
                "intent": "lookup", "keywords": ["needle"], "subquestions": [], "bridge_needed": False
            }),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}):
            def open_engine(**kwargs):
                return MemoryEngine(tmp, assets / "qwen", assets / "yuanbao", Path(tmp) / "absent-ort",
                                    callbacks=callbacks, segment_bytes=64, **kwargs)

            with self.assertRaisesRegex(ValueError, "vector_storage"):
                open_engine(vector_storage="int4")
            engine = open_engine()
            try:
                for i in range(3):
                    engine.apply([(str(i), f"note.{i}", "", f"needle {i}", None)])
                sealed = engine.compact_sealed_vectors(keep_recent_fp32=1)
                self.assertEqual(sealed["compacted_segments"], 1)
                self.assertEqual(sealed["compacted_vectors"], 1)
                self.assertLess(sealed["bytes_after"], sealed["bytes_before"])
                self.assertEqual(engine.compact_vectors()["compacted_vectors"], 2)
            finally:
                engine.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                engine.compact_vectors()
            engine = open_engine(vector_storage="compact_sq8")
            try:
                engine.apply([("3", "note.3", "", "needle 3", None)])
                self.assertEqual(engine.compact_vectors()["compacted_vectors"], 0)
                self.assertEqual(engine.get_at("note.0", 1)["body"], "needle 0")
                self.assertEqual({r[0] for r in engine.search("needle", 4)}, {"0", "1", "2", "3"})
            finally:
                engine.close()

    @unittest.skipUnless(os.environ.get("MEMORYH_TEST_GGML_DIR"), "requires the Python extension, ScaNN and tokenizers")
    def test_host_inference_with_only_tokenizers(self):
        from memoryh_store import MemoryEngine

        assets = Path(os.environ["MEMORYH_TEST_GGML_DIR"])
        observed = set()

        def embed(request):
            observed.add("embedding")
            self.assertGreater(request["timeout_s"], 0)
            for text in request["texts"]:
                if text.startswith("assistant:"):
                    self.assertIn("…", text)
                    self.assertTrue(text.endswith("tail"))
            return [[2.] + [0.] * 1023 for _ in request["texts"]]

        def rank(request):
            observed.add("rerank")
            self.assertTrue(request["instruction"])
            return [7. if "needle" in doc else -2. for _, doc in request["pairs"]]

        def plan(request):
            return {"intent": "lookup", "keywords": ["needle", "item"],
                    "subquestions": [], "bridge_needed": False}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}):
            calls = {role: ("remote_api", cb) for role, cb in [("embedding", embed), ("rerank", rank), ("plan", plan)]}
            store = MemoryEngine(tmp, assets / "qwen", assets / "yuanbao", Path(tmp) / "absent-ort", callbacks=calls)
            try:
                text = "assistant: needle " + "notes " * 1500 + "tail"
                store.apply([("raw", "D0:0", "2025-01-01", text, None),
                             ("later", "D1:0", "2025-08-01", "user: future needle", None)])
                result = store.search("Which needle?", 3, question_date="2025-02-01")
                self.assertEqual([r[0] for r in result], ["raw"])
                self.assertIn(text, result[0])
                self.assertEqual(observed, {"embedding", "rerank"})
                store.retract("D0:0", "raw")
                self.assertEqual(store.search("Which needle?", 3, question_date="2025-02-01"), [])
            finally:
                store.close()
