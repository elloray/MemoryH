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


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("everos_retrieve", SCRIPTS / "longmemeval-everos-retrieve.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ResidentRunTest(unittest.TestCase):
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
            try:
                with runner.start_worker(binary, base / "initial", addr, runner.DEFAULT_SETTINGS, None) as proc:
                    def send(op, **fields):
                        return runner.request(proc, {"op": op, **fields})

                    def gpu_pid():
                        children = subprocess.check_output(
                            ["ps", "-axo", "pid=,ppid=,comm="], text=True, errors="replace"
                        ).splitlines()
                        pids = []
                        for line in children:
                            pid, parent, exe = line.split(None, 2)
                            if parent == str(proc.pid) and Path(exe).name == "yuanbao-mps-v2":
                                pids.append(pid)
                        self.assertEqual(len(pids), 1)
                        return pids[0]

                    def search():
                        return send("search", question="What is my notebook token?", date="2026-11-29", top_k=20)["results"]

                    self.assertTrue(send("ready")["ready"])
                    initial_gpu = gpu_pid()
                    for name in ("Alpha", "Bravo"):
                        self.assertTrue(send("reset", dir=str(base / name))["reset"])
                        self.assertEqual(search(), [])
                        text = f"user: My notebook token is {name}."
                        turn = {"id": "D0:0", "date": "2026-11-28", "text": text}
                        self.assertEqual(send("insert", turns=[turn])["inserted"], 1)
                        self.assertEqual([r["memory"] for r in search()], [text])
                        self.assertEqual(gpu_pid(), initial_gpu)
                    bad = base / "ordinary-file"
                    bad.write_text("file")
                    with self.assertRaises(RuntimeError):
                        send("reset", dir=str(bad))
                    with self.assertRaisesRegex(RuntimeError, "no active store"):
                        search()
                    with self.assertRaisesRegex(RuntimeError, "no active store"):
                        send("insert", turns=[])
                    self.assertTrue(send("reset", dir=str(base / "Alpha"))["reset"])
                    self.assertEqual([r["memory"] for r in search()], ["user: My notebook token is Alpha."])
                    self.assertEqual(gpu_pid(), initial_gpu)
            finally:
                server.shutdown()
                thread.join()
