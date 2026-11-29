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
                         "requires the qwen Python extension and local models")
    def test_python_callbacks_with_native_retraction_and_as_of_search(self):
        from memoryh_store import QwenStore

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
                   MEMORYH_ENCODER_INSTANCES="1", MEMORYH_FAST_LOOKUP="0")
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, env, clear=True):
            store = QwenStore(path, root / "memoryh-models/qwen", root / "memoryh-models/yuanbao",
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
