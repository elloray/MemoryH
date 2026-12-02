import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
LONGMEMEVAL_SUITE = ROOT / "benchmarks/suites/longmemeval"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(LONGMEMEVAL_SUITE))
spec = importlib.util.spec_from_file_location("everos_retrieve", LONGMEMEVAL_SUITE / "longmemeval-everos-retrieve.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ResidentRunTest(unittest.TestCase):
    def test_new_run_selects_only_complete_metal_assets_and_honors_encoder_override(self):
        key = "MEMORYH_ENCODER_MPS_DIR"
        worker = "qwen-embedding-mps"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "ROOT", Path(tmp)),
            patch.dict(os.environ, clear=True),
        ):
            prepared = Path(tmp) / "target" / worker
            prepared.mkdir(parents=True)
            (prepared / worker).touch()
            self.assertNotIn(key, runner.new_run_settings())
            (prepared / f"{worker}.pt").touch()
            self.assertEqual(runner.new_run_settings()[key], str(prepared))
            (prepared / worker).unlink()
            (prepared / f"{worker}-v2").touch()
            self.assertNotIn(key, runner.new_run_settings())
            (prepared / f"{worker}-v2.pt").touch()
            self.assertEqual(runner.new_run_settings()[key], str(prepared))
            os.environ["MEMORYH_DERIVED_VIEWS"] = "0"
            self.assertEqual(runner.new_run_settings()["MEMORYH_DERIVED_VIEWS"], "0")
            ggml = Path(tmp) / "target/qwen-ggml"
            ggml.mkdir()
            (ggml / "memoryh-ggml").touch()
            self.assertEqual(runner.new_run_settings()[key], str(prepared))
            for path in runner.ggml_assets(ggml, "qwen-embedding.gguf"):
                path.parent.mkdir(exist_ok=True)
                path.touch()
            self.assertEqual(runner.new_run_settings()[key], str(ggml))
            quantized = Path(tmp) / "target/qwen-ggml-q8"
            quantized.mkdir()
            (quantized / "memoryh-ggml-static-v1").write_text("q8_0\n")
            (quantized / "memoryh-ggml").touch()
            self.assertEqual(runner.new_run_settings()[key], str(ggml))
            (quantized / "qwen-embedding.gguf").touch()
            self.assertEqual(runner.new_run_settings()[key], str(quantized))
            (quantized / "memoryh-ggml").unlink()
            (quantized / runner.GGML_LIBRARY).touch()
            self.assertEqual(runner.new_run_settings()[key], str(quantized))
            self.assertEqual(runner.ggml_assets(quantized, "qwen-embedding.gguf"), [
                quantized / runner.GGML_LIBRARY, quantized / "qwen-embedding.gguf",
            ])
            os.environ[key] = ""
            self.assertNotIn(key, runner.new_run_settings())
            os.environ[key] = str(Path(tmp) / "custom")
            self.assertEqual(runner.new_run_settings()[key], str((Path(tmp) / "custom").resolve()))

    def test_one_worker_finishes_each_history_before_reset_and_resume_skips_checkpoints(self):
        units = [
            {
                "index": i,
                "qa": [{"question_id": str(i), "question": "which?", "question_date": "2020-01-02"}],
                "haystack_sessions": [text],
            }
            for i, text in enumerate(("first history", "second history"))
        ]
        proc = SimpleNamespace(pid=123)
        calls = []
        turns = []

        def request(worker, message):
            self.assertIs(worker, proc)
            op = message["op"]
            calls.append(op)
            if op == "ready":
                return {"ready": True}
            if op == "reset":
                Path(message["dir"]).mkdir()
                turns.clear()
                return {"reset": True}
            if op == "insert":
                turns.extend(message["turns"])
                return {"inserted": len(message["turns"])}
            self.assertEqual(op, "search")
            return {"results": [{"id": t["id"], "memory": t["text"], "created_at": t["date"]} for t in turns]}

        def sessions(unit):
            return [{"messages": [{"dia_id": "D0:0", "speaker": "user", "timestamp_ms": 0,
                                   "text": unit["haystack_sessions"][0]}]}]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "OUT", Path(tmp)),
            patch.object(runner, "load_adapter", return_value=SimpleNamespace(sessions_of=sessions)),
            patch.object(runner, "start_worker", return_value=nullcontext(proc)) as start,
            patch.object(runner, "request", side_effect=request),
        ):
            # Repeated turn IDs across histories must still yield different originals.
            runner.run_pipeline(units, "unused", Path(__file__), 128, {})
            runner.run_pipeline(units, "unused", Path(__file__), 128, {})
            start.assert_called_once()
            self.assertEqual(calls, ["ready", "reset", "insert", "search", "reset", "insert", "search"])
            rows = [json.loads(f.read_text()) for f in sorted((Path(tmp) / "retrieval").glob("*.json"))]
            self.assertEqual([r["results"][0]["memory"] for r in rows], ["user: first history", "user: second history"])
            self.assertLessEqual(rows[0]["search_finished_at"], rows[1]["index_started_at"])
            execution = json.loads((Path(tmp) / "parallel-start.json").read_text())
            self.assertEqual(execution["max_native_histories"], 1)
            self.assertEqual(execution["local_schedule"], runner.LOCAL_SCHEDULE)
            # An interrupted run resumes only the missing result in a clean directory.
            (Path(tmp) / "retrieval/001.json").unlink()
            calls.clear()
            runner.run_pipeline(units, "unused", Path(__file__), 128, {})
            self.assertEqual(calls, ["ready", "reset", "insert", "search"])
            self.assertEqual(start.call_count, 2)

    def test_old_worker_and_timing_protocol_remain_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = out / "retrieval-config.json"
            original = '{"git_head": "old", "native_sha256": "frozen"}'
            manifest.write_text(original)
            with self.assertRaisesRegex(ValueError, "original runner"):
                runner.check_local_schedule(out)
            self.assertEqual(manifest.read_text(), original)

    @unittest.skipUnless(os.getenv("MEMORYH_TEST_RESIDENT_WORKER"), "requires the built worker and local models")
    def test_native_reset_isolates_histories_and_reuses_the_metal_process(self):
        class LookupPlan(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                plan = {"intent": "lookup", "subquestions": [], "keywords": ["notebook", "token"]}
                result = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(plan)}}]}
                body = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        binary = Path(os.environ["MEMORYH_TEST_RESIDENT_WORKER"]).resolve()
        with ThreadingHTTPServer(("127.0.0.1", 0), LookupPlan) as server, tempfile.TemporaryDirectory() as tmp:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = Path(tmp)
            addr = f"127.0.0.1:{server.server_port}"
            ggml = os.environ.get("MEMORYH_TEST_GGML_DIR")
            settings = runner.DEFAULT_SETTINGS.copy()
            if ggml:
                settings.update(MEMORYH_ENCODER_MPS_DIR=ggml, MEMORYH_YUANBAO_MPS_DIR=ggml)
            try:
                with runner.start_worker(binary, base / "initial", addr, settings, None) as proc:
                    def send(op, **fields):
                        return runner.request(proc, {"op": op, **fields})

                    def gpu_pid():
                        children = subprocess.check_output(
                            ["ps", "-axo", "pid=,ppid=,comm="], text=True, errors="replace"
                        ).splitlines()
                        pids = []
                        for line in children:
                            pid, parent, exe = line.split(None, 2)
                            names = {"memoryh-ggml"} if ggml else {"yuanbao-mps-v2", "yuanbao-mps-sdpa"}
                            if parent == str(proc.pid) and Path(exe).name in names:
                                pids.append(pid)
                        in_process = ggml and (Path(ggml) / runner.GGML_LIBRARY).is_file()
                        expected = (0 if in_process else 2) if ggml else 1
                        self.assertEqual(len(pids), expected)
                        return sorted(pids)

                    def search(question="What is my notebook token?"):
                        return send("search", question=question, date="2026-11-29", top_k=20)

                    self.assertTrue(send("ready")["ready"])
                    initial_gpu = gpu_pid()
                    for name in ("Alpha", "Bravo"):
                        self.assertTrue(send("reset", dir=str(base / name))["reset"])
                        self.assertEqual(search()["results"], [])
                        text = f"user: My notebook token is {name}."
                        turn = {"id": "D0:0", "date": "2026-11-28", "text": text}
                        self.assertEqual(send("insert", turns=[turn])["inserted"], 1)
                        found = search()
                        self.assertEqual([r["memory"] for r in found["results"]], [text])
                        block, = found["delivery_blocks"]
                        self.assertEqual(block["anchor_ids"], ["D0:0"])
                        self.assertEqual(block["source_ids"], ["D0:0"])
                        self.assertIn(text, block["text"])
                        self.assertEqual(found["profile"]["extra_window_pairs"], 0)
                        self.assertGreater(found["profile"]["split_ms"], 0)
                        self.assertEqual(gpu_pid(), initial_gpu)
                    weak = search("What color was my Martian submarine?")["profile"]
                    self.assertEqual(weak["scored_pairs"], 1)
                    bad = base / "ordinary-file"
                    bad.write_text("file")
                    with self.assertRaises(RuntimeError):
                        send("reset", dir=str(bad))
                    with self.assertRaisesRegex(RuntimeError, "no active store"):
                        search()
                    with self.assertRaisesRegex(RuntimeError, "no active store"):
                        send("insert", turns=[])
                    self.assertTrue(send("reset", dir=str(base / "Alpha"))["reset"])
                    self.assertEqual([r["memory"] for r in search()["results"]], ["user: My notebook token is Alpha."])
                    self.assertEqual(gpu_pid(), initial_gpu)
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(
        os.getenv("MEMORYH_TEST_RESIDENT_WORKER"),
        "requires the built worker and local models",
    )
    def test_serial_lookup_expands_only_the_delta_and_returns_originals(self):
        requests = []

        class BridgePlanner(BaseHTTPRequestHandler):
            def do_POST(self):
                msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "bridge_needed" in msg.get("grammar", ""):
                    requests.append("plan")
                    answer = dict(
                        intent="lookup",
                        subquestions=[],
                        keywords=["Alice", "colleague", "residence"],
                        bridge_needed=True,
                    )
                else:
                    requests.append("follow_up")
                    snippets = json.loads(msg["messages"][-1]["content"])["evidence"]
                    self.server.seen_anchor = any("Bob" in turn["text"] for snippet in snippets for turn in snippet["turns"])
                    answer = dict(
                        status="need_hop2",
                        anchor="Bob",
                        keywords=["Bob"],
                        queries=[
                            "Which district did Bob move to and where does he live now?"
                        ],
                    )
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": json.dumps(answer)},
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        settings = dict(runner.DEFAULT_SETTINGS, MEMORYH_DERIVED_VIEWS="0")
        if encoder := os.environ.get("MEMORYH_TEST_GGML_DIR") or os.environ.get("MEMORYH_TEST_EMB1_DIR"):
            settings["MEMORYH_ENCODER_MPS_DIR"] = str(Path(encoder).resolve())
        if ranker := os.environ.get("MEMORYH_TEST_GGML_DIR") or os.environ.get("MEMORYH_TEST_MPS_DIR"):
            settings["MEMORYH_YUANBAO_MPS_DIR"] = str(Path(ranker).resolve())
        rows = {
            "D1:1": "Bob is the colleague who introduced me to Alice.",
            "D2:1": "I caught up with Bob today.",
            "D2:11": "He lives in Hangzhou's West Lake District now after the move.",
        }
        rows.update({f"D2:{i}": "ok" for i in range(2, 11)})
        rows.update({f"D{n}:1": f"I watered plant number {n}." for n in range(3, 12)})
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), BridgePlanner) as server,
            tempfile.TemporaryDirectory() as tmp,
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                addr = f"127.0.0.1:{server.server_port}"
                with runner.start_worker(
                    Path(os.environ["MEMORYH_TEST_RESIDENT_WORKER"]).resolve(),
                    Path(tmp) / "db",
                    addr,
                    settings,
                    None,
                    recall_limits=(1, 1),
                ) as proc:
                    runner.request(
                        proc,
                        dict(
                            op="insert",
                            turns=[
                                dict(id=k, date="2022-03-01", text=v)
                                for k, v in rows.items()
                            ],
                        ),
                    )
                    result = runner.request(
                        proc,
                        dict(
                            op="search",
                            question="Where does the colleague who introduced me to Alice live now?",
                            date="2023-01-01",
                            top_k=3,
                            debug_recall=True,
                        ),
                    )
            finally:
                server.shutdown()
                thread.join()
        profile = result["profile"]
        self.assertEqual(requests, ["plan", "follow_up"])
        self.assertTrue(server.seen_anchor)
        self.assertIsNone(profile["hop2_error"])
        delta = profile["hop2_new_candidates"]
        self.assertGreater(delta, 0, profile)
        self.assertLessEqual(2 * delta, profile["hop2_pairs"])
        self.assertLessEqual(profile["hop2_pairs"], 2 * delta + 32)
        self.assertEqual(
            [x["id"] for x in result["results"][:2]], ["D1:1", "D2:11"], result
        )
        self.assertTrue(
            all(hit["memory"] == rows[hit["id"]] for hit in result["results"])
        )
