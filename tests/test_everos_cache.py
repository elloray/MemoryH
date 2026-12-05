import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_everos_resident import LONGMEMEVAL_SUITE, runner
import longmemeval_everos_common as common


class HistorySnapshotTest(unittest.TestCase):
    def test_namespace_tracks_ingest_inputs_across_retrieval_versions(self):
        assets = [runner.ROOT / "models/qwen/tokenizer.json", runner.ROOT / "models/qwen-embedding.gguf"]
        sources = {p: "v1" for p in ("src/storage/format.rs", "src/storage/checkpoint.rs",
                                      "src/retrieval/context.rs", "src/retrieval/text.rs",
                                      "src/metadata.rs", "src/engine/scorer.rs")}
        hashes = {str(p.relative_to(runner.ROOT)): "v1" for p in assets}
        manifest = dict(build_inputs_sha256=sources, runtime_sha256=hashes, history_writer_revision=1,
                        data_sha256="data", insert_batch=1024)
        key = runner.snapshot_namespace(manifest, assets)
        # Older stores have no separate metadata module.
        del sources["src/metadata.rs"]
        self.assertNotEqual(key, runner.snapshot_namespace(manifest, assets))
        sources["src/metadata.rs"] = "v1"
        sources["src/engine/scorer.rs"] = "new scorer"
        self.assertEqual(key, runner.snapshot_namespace(manifest, assets))
        hashes["models/qwen-embedding.gguf"] = "F16"
        self.assertNotEqual(key, runner.snapshot_namespace(manifest, assets))
        hashes["models/qwen-embedding.gguf"] = "v1"
        sources["src/storage/format.rs"] = "new WAL"
        self.assertNotEqual(key, runner.snapshot_namespace(manifest, assets))

    def test_publishes_only_closed_originals_and_opens_private_copies(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "OUT", Path(tmp)):
            root = Path(tmp)
            cache = root / "cache"
            active = None
            inserts = []

            def request(_, msg):
                nonlocal active
                if msg["op"] == "reset":
                    active = Path(msg["dir"])
                    active.mkdir(exist_ok=True)
                    return {"reset": True}
                if msg["op"] == "insert":
                    inserts.append(msg["turns"])
                    (active / "turns").write_text(msg["turns"][0]["text"])
                    (active / ".memoryh-views-v2").mkdir()
                    return {"inserted": len(msg["turns"])}
                self.assertEqual(msg["op"], "close")
                (active / "flushed").touch()
                active = None
                return {"closed": True}

            with patch.object(runner, "request", side_effect=request):
                def open_history(name, text):
                    return runner.open_snapshot(None, root / name, 1, [{"text": text}], 128, cache, "q")

                cold = open_history("first", "original")
                self.assertFalse(cold["snapshot_hit"])
                self.assertFalse((active / ".memoryh-views-v2").exists())
                self.assertTrue((active / "flushed").exists())
                (active / "turns").write_text("private change")
                warm = open_history("second", "original")
                self.assertTrue(warm["snapshot_hit"])
                self.assertEqual((active / "turns").read_text(), "original")
                self.assertFalse(open_history("third", "different")["snapshot_hit"])
                self.assertEqual(len(inserts), 2)
                frozen = cache / Path(cold["snapshot_id"]).name / "store"
                (frozen / "turns").unlink()
                with self.assertRaisesRegex(ValueError, "checksum"):
                    open_history("damaged", "original")


class BaselineGradeTest(unittest.TestCase):
    def test_only_calls_models_for_changed_inputs_or_missing_judgments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.py").write_text("def _extract_final_answer(text):\n    return text\n")
            adapter = SimpleNamespace(
                speakers_of=lambda _: ("A", "B"), CONTEXT_TEMPLATE="{episodes}",
                ANSWER_PROMPT="{question} {context}", EMPTY_RETRIEVAL_MARKER="[EMPTY]",
                JUDGE_USER_PROMPT="{question} {golden_answer} {generated_answer}",
                JUDGE_SYSTEM_PROMPT="judge", leniency_clause=lambda _: "", parse_judge_label=str,
            )
            with patch.object(common, "load_adapter", return_value=adapter), patch.object(common, "UP", root):
                grader = runner.module("everos_grade", LONGMEMEVAL_SUITE / "longmemeval-everos-grade.py")
            baseline = (root / "baseline").resolve()
            unit = {"index": 0, "qa": [{"question": "Q", "answer": "A", "category": "lookup",
                                        "question_date": "", "question_id": "qid"}]}
            row = {"index": 0, "question_id": "qid", "delivery_blocks": [{"text": "source"}], "results": []}
            file = Path("judgments/000.json")
            calls = [("answer", {}, None), ("CORRECT", {}, None)]
            with patch.object(grader, "OUT", baseline), patch.object(grader, "call", side_effect=calls):
                common.put(baseline / file, grader.grade(unit, row))
            common.put(baseline / "qa-config.json", grader.CONFIG)
            common.put(baseline / "retrieval-config.json", {"data_sha256": common.SHA})
            row["delivery_blocks"][0]["score"] = 0.9
            with (patch.object(grader, "OUT", root / "new"),
                  patch.dict(os.environ, MEMORYH_EVEROS_BASELINE=str(baseline)),
                  patch.object(grader, "call", side_effect=AssertionError("unexpected API call"))):
                reused = grader.grade(unit, row, grader.baseline_directory())
                self.assertEqual(reused["reused_from"], str(baseline))
                answer = common.read(grader.OUT / "answers/000.json")
                self.assertNotEqual(answer["evidence_sha256"],
                                    common.read(baseline / "answers/000.json")["evidence_sha256"])
                self.assertEqual(grader.grade(unit, row, baseline), reused)
                answer["final_answer"] = "independently sampled answer"
                common.put(grader.OUT / "answers/000.json", answer)
                with patch.object(grader, "call", return_value=calls[1]) as api:
                    self.assertNotIn("reused_from", grader.grade(unit, row, baseline))
                    self.assertEqual([args.args[0] for args in api.call_args_list], [grader.JUDGE])
            row["delivery_blocks"][0]["text"] = "changed"
            with patch.object(grader, "OUT", root / "changed"), patch.object(grader, "call", side_effect=calls) as api:
                self.assertNotIn("reused_from", grader.grade(unit, row, baseline))
                self.assertEqual([args.args[0] for args in api.call_args_list], [grader.ANSWER, grader.JUDGE])
            (baseline / file).unlink()
            row["delivery_blocks"][0]["text"] = "source"
            with patch.object(grader, "OUT", root / "missing"), patch.object(grader, "call", return_value=calls[1]) as api:
                self.assertNotIn("reused_from", grader.grade(unit, row, baseline))
                self.assertEqual([args.args[0] for args in api.call_args_list], [grader.JUDGE])
