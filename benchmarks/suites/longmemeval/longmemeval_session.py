# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==1.26.4", "rank-bm25==0.2.2", "tiktoken==0.12.0"]
# ///
"""Run the native MemoryEngine against all 500 official LongMemEval-S session histories."""

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_routing import routing_manifest
from official_protocol import (
    DATA_SHA256,
    export_generation_input,
    generation_entry,
    load_official_scorer,
    official_corpus,
    read_data,
)

ROOT = Path(__file__).resolve().parents[3]


def atomic_json(path, value):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


@contextmanager
def native_worker(args):
    spec = importlib.util.spec_from_file_location(
        "scann_bench", ROOT / "benchmarks/suites/scann/benchmark-scann.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    binary, model, library, runtime = bench.prepare(
        args.models_dir, example="longmemeval_runner"
    )
    with (
        bench.local_splitter(binary, model, args.out) as address,
        (args.out / "worker.log").open("a", buffering=1) as log,
    ):
        cmd = [
            ROOT / "target/release/examples/longmemeval_runner",
            args.models_dir,
            runtime,
            str(args.threads),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            env={
                **os.environ,
                "MEMORYH_SCANN_LIB": str(library),
                "MEMORYH_SPLITTER_ADDR": address,
            },
        )
        try:
            yield proc
        finally:
            proc.stdin.close()
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def score_row(output, entry, labels, scorer):
    positions = output.pop("positions")
    if (
        len(positions) != 5
        or len(set(positions)) != 5
        or any(type(i) is not int or not 0 <= i < len(labels) for i in positions)
    ):
        raise ValueError("invalid Top 5 from native MemoryEngine")
    gold = sorted({label for label in labels if "answer" in label})
    scores = scorer(positions, gold, labels, k=5)
    return {
        **output,
        "question_id": entry["question_id"],
        "question_type": entry["question_type"],
        "scored_evidence": gold,
        "methods": {
            "qwen": {
                "positions": positions,
                "corpus_ids": [labels[i] for i in positions],
                "metrics": dict(
                    zip(
                        ["recall_any@5", "recall_all@5", "ndcg_any@5"],
                        scores,
                        strict=True,
                    )
                ),
            }
        },
    }


def run(args):
    entries = read_data(args.data)
    if len(entries) != 500 or len({e["question_id"] for e in entries}) != 500:
        raise ValueError("expected 500 unique official questions")
    scorer = load_official_scorer(args.official_dir / "eval_utils.py")
    cache = args.out / "rankings"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {
        "data_sha256": DATA_SHA256,
        **routing_manifest(),
        "top_k": 5,
        "threads": args.threads,
        "engine_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:src"], cwd=ROOT, text=True
        ).strip(),
        "native_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:native"], cwd=ROOT, text=True
        ).strip(),
    }
    manifest_file = args.out / "config.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("incompatible checkpoint; select a new output directory")
    atomic_json(manifest_file, manifest)
    rows = {}
    for i, entry in enumerate(entries):
        path = cache / f"{i:03}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["index"] != i or row["question_id"] != entry["question_id"]:
                raise ValueError(f"invalid checkpoint {path}")
            rows[i] = row
    errors = {}

    def progress(active=None):
        valid = [
            v["methods"]["qwen"]["metrics"]
            for v in rows.values()
            if "_abs" not in v["question_id"]
        ]
        atomic_json(
            args.out / "retrieval-progress.json",
            {
                "total": len(entries),
                "ranked": len(rows),
                "active_question": active,
                "errors": errors,
                "scored_retrieval_questions": len(valid),
                "recall_all_at_5_so_far": mean(m["recall_all@5"] for m in valid)
                if valid
                else None,
            },
        )

    progress()
    if len(rows) < len(entries):
        with native_worker(args) as worker:
            for i, entry in enumerate(entries):
                if i in rows:
                    continue
                texts, labels = official_corpus(entry)
                job = {
                    "index": i,
                    "question": entry["question"],
                    "question_date": entry["question_date"],
                    "sessions": [
                        {"date": date, "text": text}
                        for date, text in zip(
                            entry["haystack_dates"], texts, strict=True
                        )
                    ],
                }
                progress(i + 1)
                print(
                    f"Ranking question {i + 1}/500 ({len(rows)} completed)", flush=True
                )
                worker.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
                worker.stdin.flush()
                line = worker.stdout.readline()
                if not line:
                    raise RuntimeError("native worker stopped; see worker.log")
                output = json.loads(line)
                if output["index"] != i:
                    raise ValueError("native worker response out of sequence")
                if "error" in output:
                    errors[str(i + 1)] = output["error"]
                    print(f"Retrieval error on {i + 1}: {output['error']}", flush=True)
                else:
                    row = score_row(output, entry, labels, scorer)
                    atomic_json(cache / f"{i:03}.json", row)
                    rows[i] = row
                progress()
    if len(rows) != len(entries):
        raise RuntimeError(
            "incomplete retrieval; successful questions are checkpointed"
        )
    ordered = [rows[i] for i in range(len(entries))]
    with (args.out / "predictions.jsonl").open("w") as f:
        for row in ordered:
            print(json.dumps(row, ensure_ascii=False), file=f)
    export_generation_input(entries, ordered, "qwen", args.out / "generation.jsonl")
    print("500/500 Top 5 rankings exported", flush=True)


def follow_qa(args):
    """Grade each completed ranking with the same generator and judge as the original full run."""
    import tiktoken

    import longmemeval_qa as qa

    entries = read_data(args.data)
    config = json.loads((args.out / "config.json").read_text())
    if config["data_sha256"] != DATA_SHA256 or config["top_k"] != 5:
        raise ValueError("unexpected retrieval configuration")
    prepare = qa.official_function(
        args.official_dir / "run_generation.py", "prepare_prompt"
    )
    label = qa.official_function(
        args.official_dir / "evaluate_qa.py", "get_anscheck_prompt"
    )
    qa.official_source(args.official_dir / "print_qa_metrics.py")
    tokenizer = tiktoken.get_encoding("o200k_base")
    pacer = qa.TokenPacer(1_500_000)
    answers, judgments = args.out / "answers", args.out / "judgments"
    for folder in (answers, judgments):
        folder.mkdir(exist_ok=True)
    done = {}
    cost = 0.0

    def progress(active=None):
        atomic_json(
            args.out / "qa-progress.json",
            {
                "total": len(entries),
                "answered": len(list(answers.glob("*.json"))),
                "judged": len(done),
                "correct": sum(r["autoeval_label"]["label"] for r in done.values()),
                "active_question": active,
                "cost_estimate_usd": round(cost, 4),
            },
        )

    progress()
    while len(done) < len(entries):
        available = sorted((args.out / "rankings").glob("*.json"))
        found = False
        for path in available:
            i = int(path.stem)
            if i in done:
                continue
            found = True
            rank = json.loads(path.read_text())
            entry = entries[i]
            if rank["index"] != i or rank["question_id"] != entry["question_id"]:
                raise ValueError("ranking checkpoint mismatch")
            source = generation_entry(entry, rank["methods"]["qwen"]["positions"])
            jobs, ceiling = qa.prepare_jobs([source], 5, prepare, tokenizer, label)
            answer_path, judge_path = answers / path.name, judgments / path.name
            if judge_path.exists():
                row = json.loads(judge_path.read_text())
                if (
                    row["prompt_sha256"] != jobs[0][2]
                    or row["question_id"] != entry["question_id"]
                ):
                    raise ValueError("judge checkpoint mismatch")
            else:
                if cost + ceiling > args.budget:
                    raise RuntimeError(
                        "estimated evaluation budget reached before next question"
                    )
                key = (
                    args.key_file.read_text().strip()
                    if args.key_file
                    else os.environ["OPENAI_API_KEY"]
                )
                previous = (
                    json.loads(answer_path.read_text())
                    if answer_path.exists()
                    else None
                )

                def save_answer(answer, path=answer_path, active=i + 1):
                    atomic_json(path, answer)
                    progress(active)

                progress(i + 1)
                row = qa.answer_and_judge(
                    jobs[0],
                    label,
                    key,
                    pacer,
                    tokenizer,
                    previous=previous,
                    on_answer=save_answer,
                )
                atomic_json(judge_path, row)
            done[i] = row
            cost += sum(qa.billed_cost(u) for u in row["usage"].values())
            progress()
            print(f"Judged {len(done)}/{len(entries)}", flush=True)
        if not found:
            time.sleep(3)
    output = args.out / "qa-top5.jsonl"
    with output.open("w") as f:
        for i in range(len(entries)):
            print(json.dumps(done[i], ensure_ascii=False), file=f)
    subprocess.run(
        [
            os.sys.executable,
            str(args.official_dir / "print_qa_metrics.py"),
            str(output),
            str(args.data),
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--official-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, default=ROOT / "target/memoryh-models")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--follow-qa",
        action="store_true",
        help="score rankings as they arrive using the official pipeline",
    )
    p.add_argument("--budget", type=float, help="API cost ceiling in USD")
    p.add_argument("--key-file", type=Path)
    args = p.parse_args()
    if args.follow_qa and (args.budget is None or args.budget <= 0):
        p.error("--follow-qa requires a positive --budget")
    args.models_dir = args.models_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / (".qa-lock" if args.follow_qa else ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (follow_qa if args.follow_qa else run)(args)


if __name__ == "__main__":
    main()
