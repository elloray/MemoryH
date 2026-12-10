"""Run native MemoryH retrieval on the original 500 isolated LongMemEval-S histories."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_routing import needs_bundled_splitter, routing_manifest
from longmemeval_everos_common import (
    DATA,
    DATA_REV,
    EVEROS_REV,
    LOCAL_SCHEDULE,
    OUT,
    ROOT,
    SHA,
    check_local_schedule,
    digest,
    load_adapter,
    put,
    read,
)

LIB_SUFFIX = "dylib" if sys.platform == "darwin" else "so"
GGML_LIBRARY = f"libmemoryh-ggml-ffi.{LIB_SUFFIX}"


def scann_library():
    return Path(os.environ.get("MEMORYH_SCANN_LIB", ROOT / f"target/scann-eval/deps/build/libscann_core.{LIB_SUFFIX}"))


def ort_library():
    return Path(os.environ.get("ONNX_RUNTIME_LIB", ROOT / "target/ort-cpu/build/Release" / ("libonnxruntime.1.32.0.dylib" if sys.platform == "darwin" else "libonnxruntime.so.1.32.0")))


DEFAULT_SETTINGS = {
    "MEMORYH_INVENTORY_WINDOW": "40",
    "MEMORYH_ASPECT_CANDIDATES": "16",
    "MEMORYH_ENCODER_INSTANCES": "2",
    "MEMORYH_INVENTORY_BUDGET_SECS": "30",
    "MEMORYH_VECTOR_STORAGE": "compact_sq8",
}

DEVICE_SETTINGS = (
    "MEMORYH_GGML_MAX_ROWS", "MEMORYH_GGML_TOKEN_BUDGET", "MEMORYH_GGML_UBATCH",
    "MEMORYH_EMBED_UBATCH", "MEMORYH_YUANBAO_BATCH_SIZE",
)


def ggml_assets(directory, weights, *, allow_ffi=True):
    library = directory / GGML_LIBRARY
    if allow_ffi and library.is_file() and not (directory / "memoryh-ggml").is_file():
        return [library, directory / weights]
    marker = directory / "memoryh-ggml-static-v1"
    if marker.is_file():
        return [directory / "memoryh-ggml", directory / weights, marker]
    libs = directory / "lib-b12779"
    return [directory / "memoryh-ggml", directory / weights, *(
        libs / f"lib{name}.1.dylib"
        for name in ("llama", "ggml", "ggml-base", "ggml-blas", "ggml-cpu", "ggml-metal", "ggml-rpc")
    )]


def new_run_settings():
    settings = DEFAULT_SETTINGS.copy()
    for key, worker in (
        ("MEMORYH_ENCODER_MPS_DIR", "qwen-embedding-mps"),
        ("MEMORYH_YUANBAO_MPS_DIR", "yuanbao-mps-sdpa"),
    ):
        role = "EMBED" if key == "MEMORYH_ENCODER_MPS_DIR" else "RERANK"
        if os.environ.get(f"MEMORYH_{role}_BASE_URL"):
            continue
        alias = "MEMORYH_ENCODER_GGML_DIR" if role == "EMBED" else "MEMORYH_RERANKER_GGML_DIR"
        override = os.environ.get(alias, os.environ.get(key))
        if override is not None:
            if override:
                settings[key] = str(Path(override).expanduser().resolve())
            continue
        model = "qwen-embedding.gguf" if key == "MEMORYH_ENCODER_MPS_DIR" else "yuanbao.gguf"
        ggml = next((directory for directory in (ROOT / "target/qwen-ggml-q8", ROOT / "target/qwen-ggml")
                     if all(path.is_file() for path in ggml_assets(directory, model))), None)
        if ggml is not None:
            settings[key] = str(ggml)
            continue
        prepared = ROOT / "target" / worker
        native = prepared / worker
        if key == "MEMORYH_ENCODER_MPS_DIR" and all((prepared / name).is_file() for name in (f"{worker}-v2", f"{worker}-v2.pt")):
            native = prepared / f"{worker}-v2"
        if native.is_file() and native.with_suffix(".pt").is_file():
            settings[key] = str(prepared)
    if sys.platform == "darwin" and not os.environ.get("MEMORYH_RERANK_BASE_URL"):
        ranker = Path(settings.get("MEMORYH_YUANBAO_MPS_DIR", ROOT / "target/yuanbao-mps"))
        if not any((ranker / name).is_file() for name in (GGML_LIBRARY, "memoryh-ggml")):
            settings["MEMORYH_YUANBAO_BATCH_SIZE"] = "16"
    for key in (*DEVICE_SETTINGS, "MEMORYH_MAIN_CANDIDATES", "MEMORYH_ASPECT_CANDIDATES", "MEMORYH_DIRECT_THRESHOLD", "MEMORYH_DERIVED_VIEWS", "MEMORYH_MAX_HOPS", "MEMORYH_DELIVERY_TOKENS", "MEMORYH_VECTOR_STORAGE", "MEMORYH_COMPACT_RECOMPUTE_BUDGET", "MEMORYH_COMPACT_RECOMPUTE_SIGMA"):
        if key in os.environ:
            settings[key] = os.environ[key]
    return settings


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def request(proc, obj):
    proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    reply = proc.stdout.readline()
    if not reply:
        raise RuntimeError(f"Native worker stopped ({proc.poll()}); see native.log")
    reply = json.loads(reply)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def status(number, phase, **fields):
    worker = {"question": number, "phase": phase, "updated": time.time(), **fields}
    put(OUT / "retrieval-status.json", {**worker, "workers": [worker]})


def history_turns(unit):
    turns = []
    for session in load_adapter().sessions_of(unit):
        for msg in session["messages"]:
            date = datetime.fromtimestamp(msg["timestamp_ms"] / 1000, UTC).isoformat()
            turns.append(
                {
                    "id": msg["dia_id"],
                    "text": f"{msg['speaker']}: {msg['text']}",
                    "date": date,
                }
            )
    return turns


def start_worker(binary, initial_store, address, settings, log, *, recall_limits=(128, 32)):
    env = dict(
        os.environ,
        **settings,
        MEMORYH_SPLITTER_ADDR=address,
        MEMORYH_SCANN_EXACT_THRESHOLD="19999",
        MEMORYH_SCANN_LIB=str(scann_library()),
    )
    for key in (*DEVICE_SETTINGS, "MEMORYH_ENCODER_GGML_DIR", "MEMORYH_RERANKER_GGML_DIR",
                "MEMORYH_ENCODER_MPS_DIR", "MEMORYH_MAIN_CANDIDATES",
                "MEMORYH_DIRECT_THRESHOLD", "MEMORYH_DERIVED_VIEWS", "MEMORYH_MAX_HOPS", "MEMORYH_DELIVERY_TOKENS",
                "MEMORYH_VECTOR_STORAGE", "MEMORYH_COMPACT_RECOMPUTE_BUDGET", "MEMORYH_COMPACT_RECOMPUTE_SIGMA"):
        if key not in settings:
            env.pop(key, None)
    env["MEMORYH_YUANBAO_MPS_DIR"] = settings.get("MEMORYH_YUANBAO_MPS_DIR", str(ROOT / "target/yuanbao-mps"))
    return subprocess.Popen(
        [
            binary, initial_store, ROOT / "target/memoryh-models",
            ort_library(), *map(str, recall_limits),
        ],
        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env,
    )


def store_disk_bytes(store):
    return sum(
        p.stat().st_size
        for p in store.iterdir()
        if p.is_file() and p.suffix in (".mhl", ".mhi")
    )


def build_index(proc, directory, number, turns, batch_size):
    status(number, "index", written=0, turns=len(turns))
    started_at = time.time()
    timer = time.perf_counter()
    if request(proc, {"op": "reset", "dir": str(directory)}) != {"reset": True}:
        raise RuntimeError("native worker failed to switch history")
    for first in range(0, len(turns), batch_size):
        chunk = turns[first : first + batch_size]
        payload = {"op": "insert", "turns": chunk}
        if batch_size > 128:
            payload["bulk"] = True
        if request(proc, payload)["inserted"] != len(chunk):
            raise ValueError("incomplete native ingest")
        status(number, "index", written=first + len(chunk), turns=len(turns))
    return {
        "index_started_at": started_at, "index_finished_at": time.time(),
        "index_s": time.perf_counter() - timer,
        "store_bytes": store_disk_bytes(directory),
    }


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def snapshot_namespace(manifest, encoder_assets):
    # Hash persistent formats and document preparation independently of query
    # code. The writer revision covers ingest semantics in mixed-purpose files.
    sources = ("src/storage/format.rs", "src/storage/checkpoint.rs", "src/retrieval/context.rs",
               "src/retrieval/text.rs", "src/metadata.rs")
    remote = None
    if manifest.get("encoder") == "Qwen HTTP":
        remote = {
            field: os.environ.get(f"MEMORYH_EMBED_{field}")
            for field in ("BASE_URL", "MODEL", "SPACE", "DIMENSION")
        }
    contract = {
        "writer_revision": manifest["history_writer_revision"],
        "vector_storage": manifest.get("native_settings", {}).get("MEMORYH_VECTOR_STORAGE", "fp32"),
        "data": manifest["data_sha256"],
        "insert_batch": manifest["insert_batch"],
        "index_sources": {p: manifest["build_inputs_sha256"].get(p) for p in sources},
        "encoder": {p.name: manifest["runtime_sha256"][os.path.relpath(p, ROOT)] for p in encoder_assets},
        "remote_embedding": remote,
    }
    return json_digest(contract)


def store_hashes(store):
    return {str(p.relative_to(store)): digest(p) for p in store.rglob("*") if p.is_file()}


def open_snapshot(proc, directory, number, turns, batch_size, cache, qid):
    started, timer = time.time(), time.perf_counter()
    cache.mkdir(parents=True, exist_ok=True)
    name = f"{number:03}-{json_digest([qid, turns])}"
    frozen = cache / name
    status(number, "snapshot", turns=len(turns))
    with (cache / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = frozen.is_dir()
        if not hit:
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / "snapshot"
                stage.mkdir()
                store = stage / "store"
                build_index(proc, store, number, turns, batch_size)
                if request(proc, {"op": "close"}) != {"closed": True}:
                    raise RuntimeError("native worker failed to release the indexed history")
                # Only freeze the original store. Query-time and background
                # products must belong to the run opening its private copy.
                for sidecar in [*store.glob(".memoryh-views-*"), *store.glob(".memoryh-scann-*")]:
                    shutil.rmtree(sidecar)
                (store / "LOCK").unlink(missing_ok=True)
                put(stage / "files.json", store_hashes(store))
                stage.rename(frozen)
    shutil.copytree(frozen / "store", directory)
    if store_hashes(directory) != read(frozen / "files.json"):
        raise ValueError(f"history snapshot checksum mismatch: {frozen}")
    if request(proc, {"op": "reset", "dir": str(directory)}) != {"reset": True}:
        raise RuntimeError("native worker failed to open the snapshot copy")
    return {"index_started_at": started, "index_finished_at": time.time(),
            "index_s": time.perf_counter() - timer, "snapshot_hit": hit,
            "snapshot_id": f"{cache.name}/{name}",
            "store_bytes": store_disk_bytes(directory)}


def search_and_checkpoint(unit, proc, turns, index_timing):
    index = unit["index"]
    number = index + 1
    qa = unit["qa"][0]
    status(number, "search", turns=len(turns))
    search_start = time.time()
    timer = time.perf_counter()
    try:
        reply = request(
            proc,
            {
                "op": "search",
                "question": qa["question"],
                "date": qa["question_date"],
                "top_k": 20,
            },
        )
    except RuntimeError as exc:
        if (
            str(exc)
            not in {"invalid search query: Qwen3.5-2B splitter: incomplete response",
                    "invalid search query: LLM: incomplete response"}
        ):
            raise
        # This history produced no evidence within the frozen model budget.
        # Record the model failure for the reference harness's search-error rule.
        reply = {"results": [], "search_error": str(exc)}
    search_s = time.perf_counter() - timer
    search_finish = time.time()
    hits = reply["results"]
    ids = {t["id"]: t for t in turns}
    if (
        len(hits) > 20
        or len({h["id"] for h in hits}) != len(hits)
        or any(
            h["memory"] != ids[h["id"]]["text"]
            or h["created_at"] != ids[h["id"]]["date"]
            for h in hits
        )
    ):
        raise ValueError("invalid native Top20 results")
    put(
        OUT / "retrieval" / f"{index:03}.json",
        {
            "index": index,
            "question_id": qa["question_id"],
            "turns": len(turns),
            "sessions": len(unit["haystack_sessions"]),
            **index_timing,
            "search_s": search_s,
            "search_started_at": search_start,
            "search_finished_at": search_finish,
            **reply,
        },
    )
    put(OUT / "retrieval-status.json", {"workers": []})
    outcome = reply.get("search_error") or f"{len(hits)} hits"
    print(f"{number}/500 retrieval finished: {outcome}", flush=True)


def run_pipeline(units, addr, binary, batch_size, settings, snapshot_cache=None):
    pending = []
    for unit in units:
        index = unit["index"]
        dst = OUT / "retrieval" / f"{index:03}.json"
        if dst.exists():
            row = json.loads(dst.read_text())
            if row["index"] != index or row["question_id"] != unit["qa"][0]["question_id"]:
                raise ValueError(f"checkpoint mismatch for question {index + 1}")
        else:
            pending.append(unit)
    if not pending:
        return

    started = time.time()
    startup_timer = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=OUT) as temp, (OUT / "native.log").open("a") as log:
        stores = Path(temp)
        with start_worker(binary, stores / "initial", addr, settings, log) as proc:
            if request(proc, {"op": "ready"}) != {"ready": True}:
                raise RuntimeError("native worker failed readiness handshake")
            startup = time.perf_counter() - startup_timer
            print(f"Resident worker {proc.pid} ready in {startup:.2f}s", flush=True)
            execution = OUT / "parallel-start.json"
            if not execution.exists():
                put(execution, {
                    "started_at": started, "already_retrieved": len(units) - len(pending),
                    "local_schedule": LOCAL_SCHEDULE, "worker_startup_s": startup,
                    "index_workers": 1, "search_workers": 1, "max_native_histories": 1,
                    "native_sha256": digest(binary),
                })
            previous = None
            for unit in pending:
                number = unit["index"] + 1
                directory = stores / f"history-{number}"
                turns = history_turns(unit)
                if snapshot_cache is None:
                    index_timing = build_index(proc, directory, number, turns, batch_size)
                else:
                    index_timing = open_snapshot(proc, directory, number, turns, batch_size,
                                                 snapshot_cache, unit["qa"][0]["question_id"])
                search_and_checkpoint(unit, proc, turns, index_timing)
                # reset has released the previous store and joined its index worker.
                # Delete its files outside both timed stages.
                if previous is not None:
                    shutil.rmtree(previous)
                previous = directory


def main(prepare_only):
    check_local_schedule(OUT)
    units = load_adapter().load_units(str(DATA))
    if len(units) != 500 or len({u["qa"][0]["question_id"] for u in units}) != 500:
        raise ValueError("expected 500 unique questions")
    bench = module("scann_bench", ROOT / "benchmarks/suites/scann/benchmark-scann.py")
    binary = OUT / "memoryh-native"
    mf = OUT / "retrieval-config.json"
    prior = json.loads(mf.read_text()) if mf.exists() else None
    routing = routing_manifest()
    if prior is not None and prior.get("llm_routing_sha256") != routing.get("llm_routing_sha256"):
        raise RuntimeError("Generation routing changed for this frozen run; select a fresh output directory")
    if prior is not None and not binary.is_file():
        raise RuntimeError(f"Frozen native worker missing from {OUT}")
    hashes = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            *sorted((ROOT / "src").rglob("*.rs")),
            ROOT / "src/engine/splitter/distill.gbnf",
            ROOT / "examples/locomo_runner.rs",
            ROOT / "native/ggml/memoryh-ggml.cpp",
            ROOT / "native/ggml/llama-b12779.patch",
            ROOT / "scripts/prepare-ggml.py",
            ROOT / "scripts/model_weights.py",
            ROOT / "native/mps/yuanbao-mps.cpp",
            ROOT / "scripts/prepare-yuanbao-mps.py",
            ROOT / "benchmarks/suites/scann/benchmark-scann.py",
            ROOT / "native/scann/bridge.cc",
            ROOT / "Cargo.toml",
            ROOT / "Cargo.lock",
        ]
    }
    if prior is None:
        # Cargo can reuse a previous example when two source snapshots share a
        # target directory. Key the private build by the actual inputs being frozen.
        source_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        build = OUT / "native-build" / source_hash
        bench.prepare(ROOT / "target/memoryh-models", example="locomo_runner", target_dir=build)
        temporary = binary.with_suffix(".tmp")
        shutil.copy2(build / "release/examples/locomo_runner", temporary)
        temporary.replace(binary)
    settings = prior["native_settings"] if prior else new_run_settings()
    manifest = {
        "data_sha256": SHA,
        "data_revision": DATA_REV,
        "everos_revision": EVEROS_REV,
        "native_sha256": digest(binary),
        "native_settings": settings,
        **routing,
        "local_schedule": LOCAL_SCHEDULE,
        "build_inputs_sha256": hashes,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "top_k": 20,
        "vector_limit": 128,
        "keyword_limit": 32,
        "exact_threshold": 19_999,
        "unit": "one dated speaker turn",
        "reranker": "Yuanbao MPS",
        "insert_batch": 1024,
        "splitter_slots": 4,
        "cache_prompt": True,
        "context_per_slot": prior.get("context_per_slot", 2048) if prior else 4096,
        "cache_mib": prior.get("cache_mib", 64) if prior else bench.DEFAULT_SPLITTER_CACHE_MIB,
    }
    models = ROOT / "target/memoryh-models"
    paths = [
        models / "qwen/tokenizer.json", models / "yuanbao/tokenizer.json",
        scann_library(),
    ]
    remote_embed = bool(os.environ.get("MEMORYH_EMBED_BASE_URL"))
    remote_rank = bool(os.environ.get("MEMORYH_RERANK_BASE_URL"))
    # Preserve existing frozen Mac manifests; HTTP-only workers need just the tokenizers.
    cpu_encoder = not (remote_embed or settings.get("MEMORYH_ENCODER_MPS_DIR"))
    cpu_ranker = not (remote_rank or settings.get("MEMORYH_YUANBAO_MPS_DIR"))
    if cpu_encoder or cpu_ranker or prior and not (remote_embed or remote_rank) and any("onnxruntime" in p for p in prior["runtime_sha256"]):
        paths.append(ort_library())
    if needs_bundled_splitter():
        paths.extend([models / "splitter" / bench.GGUF, bench.DEPS / "llama/llama-server"])
    # Frozen binaries only select protocols they supported when first built.
    knows_ggml = not prior or prior.get("ggml_protocol") == 1
    knows_ffi = not prior or prior.get("ggml_ffi_protocol") == 1
    if knows_ffi:
        manifest["ggml_ffi_protocol"] = 1
    if knows_ggml:
        manifest["ggml_protocol"] = 1

    mps = Path(settings.get("MEMORYH_YUANBAO_MPS_DIR", ROOT / "target/yuanbao-mps"))
    if remote_rank:
        manifest["reranker"] = "Yuanbao HTTP"
    elif knows_ggml and ((mps / "memoryh-ggml").is_file() or
                       (knows_ffi and (mps / GGML_LIBRARY).is_file())):
        paths.extend(ggml_assets(mps, "yuanbao.gguf", allow_ffi=knows_ffi))
        if knows_ffi and (mps / GGML_LIBRARY).is_file():
            paths.append(mps / GGML_LIBRARY)
        manifest["reranker"] = "Yuanbao ggml-metal" if sys.platform == "darwin" else "Yuanbao ggml-cuda"
    else:
        worker = "yuanbao-mps-v2" if (mps / "yuanbao-mps-v2").is_file() else "yuanbao-mps"
        if not prior or prior.get("mps_protocol") == 3:
            manifest["mps_protocol"] = 3
            if (mps / "yuanbao-mps-sdpa").is_file():
                worker = "yuanbao-mps-sdpa"
        paths.extend([mps / worker, mps / f"{worker}.pt"])
    if remote_embed:
        manifest["encoder"] = "Qwen HTTP"
        weights = None
    elif encoder := settings.get("MEMORYH_ENCODER_MPS_DIR"):
        directory = Path(encoder)
        if knows_ggml and ((directory / "memoryh-ggml").is_file() or
                           (knows_ffi and (directory / GGML_LIBRARY).is_file())):
            paths.extend(ggml_assets(directory, "qwen-embedding.gguf", allow_ffi=knows_ffi))
            weights = directory / "qwen-embedding.gguf"
            if knows_ffi and (directory / GGML_LIBRARY).is_file():
                paths.append(directory / GGML_LIBRARY)
        else:
            worker = "qwen-embedding-mps"
            if not prior or prior.get("embedding_protocol") == 2:
                manifest["embedding_protocol"] = 2
                if all((directory / name).is_file() for name in (f"{worker}-v2", f"{worker}-v2.pt")):
                    worker += "-v2"
            paths.extend([directory / worker, directory / f"{worker}.pt"])
            weights = directory / f"{worker}.pt"
    else:
        weights = models / "qwen/model_int8.onnx"
        paths.append(weights)
    manifest["runtime_sha256"] = {os.path.relpath(p, ROOT): digest(p) for p in dict.fromkeys(paths)}
    assets = [models / "qwen/tokenizer.json"] + ([weights] if weights else [])
    snapshot_cache = None
    if prior is None:
        root = os.environ.get("MEMORYH_EVEROS_SNAPSHOTS", str(ROOT / "target/longmemeval-history-snapshots"))
        if root:
            # Bump when changing how the runner writes turns or encodes documents.
            manifest["history_writer_revision"] = 2
            namespace = snapshot_namespace(manifest, assets)
            manifest["history_snapshots"] = str(Path(root).expanduser().resolve() / namespace)
    frozen_manifest = prior or manifest
    if frozen_manifest.get("history_snapshots"):
        snapshot_cache = Path(frozen_manifest["history_snapshots"])
        if snapshot_cache.name != snapshot_namespace(frozen_manifest, assets):
            raise RuntimeError("Embedding or index configuration changed for this frozen run")
    if prior is not None:
        if prior["runtime_sha256"] != manifest["runtime_sha256"]:
            raise RuntimeError(f"Model or runtime changed for frozen run {OUT}")
        for key in ("insert_batch", "splitter_slots", "cache_prompt"):
            manifest[key] = prior[key]
        if any(
            prior[k] != manifest[k]
            for k in (
                "native_sha256",
                "data_sha256",
                "top_k",
                "vector_limit",
                "keyword_limit",
                "exact_threshold",
                "unit",
                "reranker",
            )
        ):
            raise RuntimeError("different retrieval configuration")
    else:
        put(mf, manifest)
    if prepare_only:
        print(f"Prepared {OUT} ({manifest['native_sha256']})")
        return
    with bench.local_splitter(
        bench.DEPS / "llama/llama-server",
        ROOT / "target/memoryh-models/splitter" / bench.GGUF,
        OUT,
        slots=manifest["splitter_slots"], cache_prompt=manifest["cache_prompt"],
        context_per_slot=manifest["context_per_slot"], cache_mib=manifest["cache_mib"],
    ) as addr:
        run_pipeline(units, addr, binary, manifest["insert_batch"], settings, snapshot_cache)
    put(
        OUT / "retrieval-status.json",
        {"phase": "complete", "ranked": 500, "updated": time.time()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true",
                        help="verify the inputs and freeze the native worker and settings, then exit")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "retrieval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.prepare_only)
