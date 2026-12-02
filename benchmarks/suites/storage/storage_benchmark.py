# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["apsw==3.54.1.0"]
# ///

"""Compare record reads for the same MemoryH Top-3 retrieval trace against SQLite (APSW)."""

import argparse
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import apsw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_storage import READ_RECORD, SQLiteStorage, apply_native, open_native


ROOT = Path(__file__).resolve().parents[3]
CACHE_BYTES = 16 * 1024 * 1024
BLOCK_CACHE_BYTES = 4 * 1024 * 1024
TOP_K = 3


class UncachedFile(apsw.VFSFile):
    def __init__(self, name, flags):
        import fcntl

        self.fd = None
        super().__init__("", name, flags)
        try:
            filename = name.filename() if isinstance(name, apsw.URIFilename) else name
            self.fd = os.open(filename, os.O_RDONLY)
            fcntl.fcntl(self.fd, getattr(fcntl, "F_NOCACHE", 48), 1)
        except BaseException:
            self.xClose()
            raise

    def xRead(self, amount, offset):
        read = os.pread(self.fd, amount, offset)
        while len(read) < amount:
            remainder = os.pread(self.fd, amount - len(read), offset + len(read))
            if not remainder:
                break
            read += remainder
        return read

    def xClose(self):
        try:
            if self.fd is not None:
                fd, self.fd = self.fd, None
                os.close(fd)
        finally:
            super().xClose()


class UncachedVFS(apsw.VFS):
    name = "memoryh-benchmark-uncached"

    def __init__(self):
        super().__init__(self.name, "")

    def xOpen(self, name, flags):
        if flags[0] & apsw.SQLITE_OPEN_MAIN_DB:
            return UncachedFile(name, flags)
        return apsw.VFSFile("", name, flags)


class SQLiteReader:
    def __init__(self, path, vfs=None):
        self.db = apsw.Connection(str(path), flags=apsw.SQLITE_OPEN_READONLY, vfs=vfs)
        self.db.execute(f"PRAGMA cache_size=-{CACHE_BYTES // 1024}")
        self.db.execute("PRAGMA mmap_size=0").fetchall()

    def close(self):
        self.db.close()

    def read(self, record_id):
        return self.db.execute(READ_RECORD, (record_id,)).fetchone()

    def clear_cache(self):
        self.db.execute("PRAGMA shrink_memory")

    def counters(self):
        return tuple(
            self.db.status(metric)[0]
            for metric in (
                apsw.SQLITE_DBSTATUS_CACHE_HIT,
                apsw.SQLITE_DBSTATUS_CACHE_MISS,
            )
        ) + (0, 0)


class RustReader:
    def __init__(self, path, cold=False, uncached=False, with_blocks=False):
        self.db = open_native(
            path,
            0 if cold else CACHE_BYTES,
            uncached_disk=uncached,
            block_cache_bytes=BLOCK_CACHE_BYTES if with_blocks else 0,
        )

    def close(self):
        self.db.close()

    def read(self, record_id):
        return self.db.read(record_id)

    def clear_cache(self):
        pass

    def counters(self):
        hits, _, reads = self.db.cache_stats()
        return (hits, reads, *self.db.block_cache_stats())


@dataclass
class Measurement:
    durations: list = field(default_factory=list)
    hits: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    block_hits: int = 0
    block_reads: int = 0

    def run(self, reader, trace, originals, repeats=1, *, cold=False, warm=False):
        if warm:
            for record_id in dict.fromkeys(trace):
                if reader.read(record_id) != originals[record_id]:
                    raise ValueError(f"预热读取原文不符：{record_id}")
        hit_start, miss_start, block_hit_start, block_read_start = reader.counters()
        previous_misses = miss_start
        for _ in range(repeats):
            for record_id in trace:
                if cold:
                    reader.clear_cache()
                start = perf_counter_ns()
                original = reader.read(record_id)
                self.durations.append(perf_counter_ns() - start)
                misses = reader.counters()[1]
                self.hits += misses == previous_misses
                previous_misses = misses
                if original != originals[record_id]:
                    raise ValueError(f"读取原文不符：{record_id}")
        cache_hits, cache_misses, block_hits, block_reads = reader.counters()
        self.cache_hits += cache_hits - hit_start
        self.cache_misses += cache_misses - miss_start
        self.block_hits += block_hits - block_hit_start
        self.block_reads += block_reads - block_read_start


def build_trace(fixture):
    originals = {
        row["id"]: (row["source"], row["text"])
        for stage in ("memories", "corrections")
        for row in fixture[stage]
    }
    with TemporaryDirectory(prefix="memoryh-trace-") as tmp:
        with closing(open_native(Path(tmp) / "trace-store")) as native:
            trace = []
            for stage in ("memories", "corrections"):
                apply_native(native, fixture[stage])
                for q in fixture["questions"]:
                    if q["stage"] == stage:
                        whole, *_ = native.search([(q["text"], None)], TOP_K, 2)
                        trace.extend(whole[0][:TOP_K])
    return trace, originals


def seed_stores(root, fixture):
    rust_path, sqlite_path = root / "native", root / "baseline.sqlite3"
    with closing(open_native(rust_path)) as native, closing(SQLiteStorage(sqlite_path)) as sqlite:
        for stage in ("memories", "corrections"):
            apply_native(native, fixture[stage])
            sqlite.apply(fixture[stage])
    return rust_path, sqlite_path


def measure(open_reader, trace, originals, rounds, *, fresh_handles=False, cold=False, warm=False):
    result = Measurement()
    if fresh_handles:
        for _ in range(rounds):
            with closing(open_reader()) as reader:
                result.run(reader, trace, originals)
    else:
        with closing(open_reader()) as reader:
            result.run(reader, trace, originals, rounds, cold=cold, warm=warm)
    return result


def print_report(measurements, fixture, trace, rounds, root):
    print("# MemoryH · Rust 与 SQLite 原文读取对照\n")
    print(
        f"同一批 {len(fixture['questions'])} 道中文题检索轨迹，"
        f"计时回放 Top 3 共 {len(trace)} 次原文读取，"
        f"覆盖 {len(set(trace))} 个记录 ID，每档 {rounds} 轮。\n"
    )
    print(
        f"环境为 {platform.platform()}，Python {platform.python_version()}，"
        f"SQLite {apsw.sqlitelibversion()}（APSW），测试目录位于 `{root}` 下。"
        "缓存预算均为 16 MiB，其中 Rust 块缓存配置分配最多 4 MiB 给 4 KiB 块、12 MiB 给原文。\n"
    )
    print("| 场景 | 后端 | 读取样本 | P50（µs） | P95（µs） | 读取命中率 | 主缓存命中 / 磁盘计数 | 块命中 / 读块次数 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for stage, backend, result in measurements:
        ordered = sorted(result.durations)
        count = len(ordered)
        print(
            f"| {stage} | {backend} | {count:,} | {median(ordered) / 1000:.2f} | "
            f"{ordered[ceil(0.95 * count) - 1] / 1000:.2f} | {result.hits / count:.2%} | "
            f"{result.cache_hits:,} / {result.cache_misses:,} | "
            f"{result.block_hits:,} / {result.block_reads:,} |"
        )


def main():
    parser = argparse.ArgumentParser(description="回放同一批 Top 3，比较 Rust 和 SQLite 原文读取与缓存")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--work-dir", type=Path, help="两种数据库共同使用的临时文件父目录")
    parser.add_argument("--uncached-io", action="store_true", help="额外测量 macOS F_NOCACHE 冷读")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds 必须大于零")
    if args.uncached_io and sys.platform != "darwin":
        parser.error("--uncached-io 需要 macOS")

    fixture = json.loads((ROOT / "benchmarks/fixtures/cases.json").read_text(encoding="utf-8"))
    trace, originals = build_trace(fixture)
    with TemporaryDirectory(prefix="memoryh-read-bench-", dir=args.work_dir) as directory:
        root = Path(directory).resolve()
        rust_path, sqlite_path = seed_stores(root, fixture)
        measurements = []
        stages = (
            ("首次回放", {"fresh_handles": True}),
            ("引擎冷读", {"cold": True}),
            ("内存热读", {"warm": True}),
        )
        for name, options in stages:
            readers = {
                "Rust 原文": partial(RustReader, rust_path, cold=options.get("cold", False)),
                "SQLite": partial(SQLiteReader, sqlite_path),
            }
            if not options.get("cold"):
                readers["Rust 原文 + 块"] = partial(RustReader, rust_path, with_blocks=True)
            for backend, reader in readers.items():
                test = measure(reader, trace, originals, args.rounds, **options)
                measurements.append((name, backend, test))
        if args.uncached_io:
            vfs = UncachedVFS()
            try:
                readers = {
                    "Rust 原文": partial(RustReader, rust_path, cold=True, uncached=True),
                    "SQLite": partial(SQLiteReader, sqlite_path, vfs=vfs.name),
                }
                for backend, reader in readers.items():
                    test = measure(reader, trace, originals, args.rounds, cold=True)
                    measurements.append(("F_NOCACHE 冷读", backend, test))
                readers = {
                    "Rust 原文": partial(RustReader, rust_path, uncached=True),
                    "SQLite": partial(SQLiteReader, sqlite_path, vfs=vfs.name),
                    "Rust 原文 + 块": partial(RustReader, rust_path, uncached=True, with_blocks=True),
                }
                for backend, reader in readers.items():
                    test = measure(reader, trace, originals, args.rounds, fresh_handles=True)
                    measurements.append(("F_NOCACHE 首次回放", backend, test))
            finally:
                vfs.unregister()
        print_report(measurements, fixture, trace, args.rounds, root.parent)


if __name__ == "__main__":
    main()
