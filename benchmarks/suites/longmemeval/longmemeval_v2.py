"""Register MemoryH as a Small-tier backend for the upstream LongMemEval-V2 harness."""

import argparse
import atexit
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from llm_routing import routing_manifest
WORK = ROOT / "target/lme-v2"
UPSTREAM = WORK / "official"
DATA = WORK / "data"
sys.path.insert(0, str(UPSTREAM))
from data.public_data import load_haystack, load_questions
from evaluation import run_eval
from memory_modules.memory import Memory, register_memory


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False)
    Path(f.name).replace(path)


def status(phase, detail):
    path = WORK / "progress.json"
    state = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "reader": "Qwen3.5-9B",
            "totals": {
                domain: len(load_questions(DATA, domain))
                for domain in ("web", "enterprise")
            },
        }
    )
    if "MEMORYH_READER_CONFIG" in os.environ:
        state["reader"] = os.environ["MEMORYH_READER_CONFIG"]
    atomic(path, dict(state, phase=phase, detail=detail))


def digest(data):
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def safe_file_id(s):
    if not s or Path(s).name != s or s in (".", ".."):
        raise ValueError("invalid dataset ID")
    return s


def make_states(traj):
    tid = safe_file_id(traj["id"])
    states = []
    for n, state in enumerate(traj["states"]):
        tree = state["accessibility_tree"]
        # Preserve landmarks, controls and actual labels from the original page.
        lines = [
            v.strip() for v in tree.splitlines() if v.strip() and " generic," not in v
        ]
        text = "\n".join(
            [
                traj["goal"][:280],
                state["url"][:210],
                (state["action"] or "")[:250],
                (state["thought"] or "")[:480],
                "\n".join(lines)[:750],
            ]
        )
        states.append(
            {"id": f"{tid}/{n}", "text": text, "screenshot": state["screenshot"]}
        )
    return states


@register_memory
class MemoryH(Memory):
    memory_type = "memoryh"

    def __init__(self, params):
        super().__init__(params)
        self.out = Path(params["output"])
        self.progress = self.out / "progress"
        self.screenshots = {}
        self.stack = ExitStack()
        self.proc = None
        atexit.register(self.close)

    def start(self):
        if self.proc is not None:
            return
        spec = importlib.util.spec_from_file_location(
            "scann_bench", ROOT / "benchmarks/suites/scann/benchmark-scann.py"
        )
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        models = ROOT / "target/memoryh-models"
        binary, model, library, runtime = bench.prepare(
            models, example="longmemeval_v2"
        )
        address = self.stack.enter_context(
            bench.local_splitter(binary, model, self.out)
        )
        log = self.stack.enter_context((self.out / "native.log").open("a"))
        self.proc = subprocess.Popen(
            [
                ROOT / "target/release/examples/longmemeval_v2",
                self.out / "index",
                models,
                runtime,
                "4",
            ],
            env={
                **os.environ,
                "MEMORYH_SCANN_LIB": str(library),
                "MEMORYH_SPLITTER_ADDR": address,
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        # The ready handshake completes model loading outside query timing.
        if self.request({"op": "insert", "states": []}) != {"inserted": 0}:
            raise RuntimeError("native startup handshake failed")

    def request(self, message):
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(
                f"MemoryH worker exited; inspect {self.out / 'native.log'}"
            )
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
            self.proc.stdout.close()
            self.proc = None
        self.stack.close()

    def insert(self, trajectory):
        tid = safe_file_id(trajectory["id"])
        states = make_states(trajectory)
        if not states:
            raise ValueError(f"Empty trajectory {tid}")
        marker = self.progress / "indexed" / f"{tid}.json"
        signature = digest(states)
        if marker.exists():
            if json.loads(marker.read_text())["digest"] != signature:
                raise ValueError(
                    "Index differs from input; use a fresh output directory"
                )
        else:
            self.start()
            result = self.request(
                {
                    "op": "insert",
                    "states": [{"id": s["id"], "text": s["text"]} for s in states],
                }
            )
            if result["inserted"] != len(states):
                raise ValueError("Incomplete native insert")
            atomic(marker, {"digest": signature, "states": len(states)})
        for state in states:
            self.screenshots[state["id"]] = state["screenshot"]

    def query(self, query, query_image=None):
        hits = self.request({"op": "query", "question": query})["records"]
        context = []
        for hit in hits:
            image = (DATA / self.screenshots[hit["id"]]).resolve(strict=True)
            image.relative_to(DATA.resolve())
            context.extend(
                [
                    {"type": "text", "value": hit["text"]},
                    {"type": "image", "value": str(image)},
                ]
            )
        return context


def get_domain_ids(domain):
    questions = load_questions(DATA, domain)
    haystacks = load_haystack(DATA, "small")
    ids = haystacks[questions[0]["id"]]
    if len(set(ids)) != 100 or any(haystacks[q["id"]] != ids for q in questions):
        raise ValueError("Expected the official shared Small haystack")
    return ids


def select_trajectories(domain):
    ids = set(get_domain_ids(domain))
    path = WORK / f"{domain}-trajectories.jsonl"
    if not path.exists():
        with (
            (DATA / "trajectories.jsonl").open("rb") as src,
            NamedTemporaryFile(dir=WORK, delete=False) as dest,
        ):
            seen = set()
            for line in src:
                row = json.loads(line)
                if row["id"] in ids:
                    if row["domain"] != domain or row["id"] in seen:
                        raise ValueError("Invalid Small trajectory mapping")
                    dest.write(line)
                    seen.add(row["id"])
            if seen != ids:
                raise ValueError("Incomplete Small trajectory set")
        Path(dest.name).replace(path)
    return path


class RetrievalComplete(Exception):
    """Both the evidence and upstream query timings have been checkpointed."""


def run_official(domain, out, params, paths, retrieval_only):
    """Use the upstream prompts, timer, reader, scorer and aggregation unchanged."""
    from evaluation import harness

    run_eval.METHODS.add("memoryh")
    run_eval.build_memory_config = lambda args, data_root: {
        "memory_type": "memoryh",
        "memory_params": params,
    }
    # Same raw trajectory objects; only materialize the 100 IDs selected for this domain.
    upstream_load = harness.load_trajectories
    harness.load_trajectories = lambda _: upstream_load(str(paths))
    build_prompt = harness.build_prompt_row
    generate = harness.generate_all_reader_outputs
    score = harness.score_prediction
    workers = []
    progress = out / "progress"
    protocol = {
        "dataset": (DATA / "checksums.sha256").read_text(),
        "upstream": subprocess.check_output(
            ["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True
        ).strip(),
        "adapter": digest(
            [inspect.getsource(make_states), inspect.getsource(MemoryH.query)]
        ),
        "native": hashlib.sha256(
            (ROOT / "examples/longmemeval_v2.rs").read_bytes()
        ).hexdigest(),
        "domain": domain,
        "top_k": 5,
        **routing_manifest(),
    }
    manifest = progress / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise RuntimeError(
            "Saved predictions belong to a different protocol; select a fresh evaluation directory"
        )
    atomic(manifest, protocol)

    def retrieve(item, **kwargs):
        path = progress / "queries" / (safe_file_id(item["question_id"]) + ".json")
        if path.is_file():
            row = json.loads(path.read_text())
            if (
                row["question_text"] != item["question_text"]
                or row["haystack_ids"] != kwargs["haystack_ids"]
            ):
                raise RuntimeError("Query checkpoint does not match official inputs")
            return row
        memory = kwargs["memory"]
        if not workers:
            workers.append(memory)
            memory.start()
            status(
                "MemoryH 正在检索",
                f"{domain} · 从该环境的 100 条历史轨迹中检索前五个状态，保留文本与截图。",
            )
        row = build_prompt(item, **kwargs)
        # Save path-bearing prompt parts. Rebuild the identical base64 request just before reading.
        del row["messages"]
        atomic(path, row)
        return row

    def score_once(row, config):
        path = progress / "judgments" / (safe_file_id(row["question_id"]) + ".json")
        signature = digest(
            [row["response_raw"], row["answer_gold"], row["eval_function"]]
        )
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["signature"] != signature:
                raise RuntimeError("Judge checkpoint differs from answer")
            return saved["correct"], saved["eval"], saved["unknown"]
        correct, name, unknown = score(row, config)
        atomic(
            path,
            {
                "signature": signature,
                "correct": correct,
                "eval": name,
                "unknown": unknown,
            },
        )
        return correct, name, unknown

    async def generate_saved(args, rows):
        for worker in workers:
            worker.close()
        gc.collect()
        if retrieval_only:
            raise RetrievalComplete()
        reader_manifest = progress / "reader-protocol.json"
        reader_protocol = {
            "model": args.model,
            "config": os.environ["MEMORYH_READER_CONFIG"],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_completion_tokens": args.max_completion_tokens,
            "thinking": args.reader_enable_thinking,
        }
        if (
            reader_manifest.exists()
            and json.loads(reader_manifest.read_text()) != reader_protocol
        ):
            raise RuntimeError("Reader configuration differs from saved answers")
        atomic(reader_manifest, reader_protocol)
        status("Qwen 作答与官方判分", f"{domain} · 每题独立保存模型答案和官方判分。")
        outputs = {}
        config = harness.make_eval_config(args)
        for row in rows:
            qid = safe_file_id(row["question_id"])
            path = progress / "answers" / (qid + ".json")
            if path.exists():
                output = json.loads(path.read_text())
            else:
                messages, _ = harness.build_messages(
                    system_prompt=harness.get_system_prompt(domain),
                    question_text=row["question_text"],
                    image_path=row["question_image"],
                    memory_context=row["memory_context"],
                )
                batch = await generate(args, [dict(row, messages=messages)])
                output = batch[qid]
                if not output["response_raw"]:
                    raise RuntimeError(
                        f"Reader returned empty output for {qid}; check the endpoint and retry"
                    )
                atomic(path, output)
            outputs[qid] = output
            score_once(dict(row, **output), config)
        return outputs

    harness.build_prompt_row = retrieve
    harness.generate_all_reader_outputs = generate_saved
    harness.score_prediction = score_once
    sys.argv = [
        str(UPSTREAM / "evaluation/run_eval.py"),
        "--method",
        "memoryh",
        "--tier",
        "small",
        "--domain",
        domain,
        "--data-root",
        str(DATA),
        "--output-dir",
        str(out),
        "--reader-max-concurrent-requests",
        "1",
        "--reader-api-key-env",
        "MEMORYH_READER_API_KEY",
        "--evaluator-model",
        "gpt-5.2",
        "--evaluator-reasoning-effort",
        "medium",
    ]
    try:
        run_eval.main()
    except RetrievalComplete:
        if not retrieval_only:
            raise


def compare():
    import urllib.request

    from leaderboard.compute_lafs import Point, lafs_summary_for_submission
    from leaderboard.submission_utils import (
        build_metric_overview,
        combine_domain_metrics,
        validate_run,
        validate_run_pair,
    )

    runs = []
    for domain in ("web", "enterprise"):
        out = WORK / "runs" / f"memoryh_{domain}_small"
        expected = {r["id"] for r in load_questions(DATA, domain)}
        actual = [
            json.loads(line)["question_id"]
            for line in (out / "per_question.jsonl").open()
        ]
        if set(actual) != expected or len(actual) != len(expected):
            raise RuntimeError(f"{domain} does not cover the official Small split")
        runs.append(validate_run(out, domain, "small", "memoryh"))
    validate_run_pair(*runs)
    reader_configs = [
        json.loads(
            (
                WORK
                / "runs"
                / f"memoryh_{domain}_small"
                / "progress/reader-protocol.json"
            ).read_text()
        )
        for domain in ("web", "enterprise")
    ]
    if reader_configs[0] != reader_configs[1]:
        raise RuntimeError("Reader configurations differ between the two Small domains")
    metrics = build_metric_overview(combine_domain_metrics(*runs))
    accuracy = 100 * metrics["overall_full_set"]
    latency = metrics["memory_query_avg_seconds"]
    gain = lafs_summary_for_submission(
        "small", [Point("MemoryH Top 5", acc=accuracy, latency=latency)]
    )["lafs_gain"]
    with urllib.request.urlopen(
        "https://xiaowu0162.github.io/longmemeval-v2/static/data/leaderboard.json",
        timeout=30,
    ) as f:
        leaderboard = json.load(f)
    atomic(WORK / "leaderboard.json", leaderboard)
    peers = [
        s["results"]["small"]
        for s in leaderboard["systems"]
        if s["role"] == "submission" and "small" in s["results"]
    ]
    rank = 1 + sum(
        (p["lafsGain"], max(point["accuracy"] for point in p["operatingPoints"]))
        > (gain, accuracy)
        for p in peers
    )
    atomic(
        WORK / "result.json",
        {
            "name": f"MemoryH（本地对照第 {rank}）",
            "accuracy": accuracy,
            "latency": latency,
            "gain": gain,
            "rank": rank,
            "reader": reader_configs[0],
            "listed_submissions": len(peers),
        },
    )
    status("评测完成", "已按官方 Small 双环境汇总，排名为与公开提交的本地对照。")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["index", "retrieve", "run", "compare"])
    p.add_argument("domain", nargs="?", choices=["web", "enterprise"])
    args = p.parse_args()
    if args.phase == "compare":
        return compare()
    if not args.domain:
        p.error("index and run require a domain")
    out = WORK / "runs" / f"memoryh_{args.domain}_small"
    out.mkdir(parents=True, exist_ok=True)
    params = {"output": str(out), "top_k": 5}
    paths = select_trajectories(args.domain)
    if args.phase == "run" and not os.getenv("MEMORYH_READER_CONFIG"):
        p.error(
            "Set MEMORYH_READER_CONFIG to a description of the actual Qwen3.5-9B reader and its precision"
        )
    if args.phase == "index":
        status("正在建立 MemoryH 索引", f"{args.domain} · 每个历史页面状态独立入库。")
        rows = {r["id"]: r for r in map(json.loads, paths.open())}
        memory = MemoryH(params)
        try:
            for tid in get_domain_ids(args.domain):
                memory.insert(rows[tid])
        finally:
            memory.close()
        return
    run_official(args.domain, out, params, paths, args.phase == "retrieve")


if __name__ == "__main__":
    main()
