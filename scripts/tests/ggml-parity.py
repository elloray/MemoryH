"""Compare an installed C ABI library against a previous framed worker, using the same weights."""
import argparse
import ctypes as c
import math
from pathlib import Path
import struct
import subprocess
import sys

U = c.c_uint32
I = c.POINTER(U)
F = c.POINTER(c.c_float)
H = c.c_void_p


class Group(c.Structure):
    _fields_ = [("prefix", I), ("prefix_len", c.c_size_t), ("rows", c.POINTER(I)),
                ("lengths", I), ("count", U)]


def ids(row):
    return (U * len(row))(*row)


def frame(row):
    return struct.pack(f"<{len(row)}I", *row)


def verify(native, old, embedding):
    name = "qwen-embedding" if embedding else "yuanbao"
    width = 1024 if embedding else 2
    weights = native / (name + ".gguf")
    lib = c.CDLL(str(native / ("libmemoryh-ggml-ffi." + ("dylib" if sys.platform == "darwin" else "so"))))
    handle = H()
    q8 = c.c_bool()

    def call(symbol, types, *args):
        fn = getattr(lib, "memoryh_ggml_" + symbol)
        fn.argtypes = types + [c.c_char_p, c.c_size_t]
        error = c.create_string_buffer(512)
        if fn(*args, error, len(error)):
            raise RuntimeError(error.value.decode())

    call("open", [c.c_char_p, c.c_bool, c.POINTER(H), c.POINTER(c.c_bool)],
         bytes(weights), embedding, c.byref(handle), c.byref(q8))
    try:
        with subprocess.Popen([old, weights, "embedding" if embedding else "rank"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            expected = (b"GGEQ" if q8.value else b"GGE1") if embedding else b"GGR1"
            assert worker.stdout.read(4) == expected
            groups = []
            buffers = []
            rows_total = 0
            result = []
            lengths_by_prefix = [[3, 78, 31], [64], [93, 18, 211], [21, 11]]
            # Exercise an internal micro-batch boundary and both deployed context limits.
            lengths_by_prefix.append([513, 2048] if embedding else [445])
            for n, lengths in enumerate(lengths_by_prefix):
                prefix = list(range(100, 160)) + [240 + n] * 7
                rows = [list(range(40 + i, 40 + i + length)) for i, length in enumerate(lengths)]
                pointers = (I * len(rows))(*[ids(row) for row in rows])
                sizes = ids(lengths)
                if not embedding:
                    worker.stdin.write(frame([0, len(prefix)] + prefix))
                worker.stdin.write(frame([len(rows), max(lengths)] + lengths + sum(rows, [])))
                group = Group(ids(prefix), len(prefix), pointers, sizes, len(rows))
                groups.append(group)
                buffers.append((pointers, sizes))
                rows_total += len(rows)
                if embedding:
                    out = (c.c_float * (width * len(rows)))()
                    call("embed", [H, c.POINTER(I), I, U, F, c.c_size_t], handle, pointers, sizes, len(rows), out, len(out))
                    result.extend(out)
            worker.stdin.write(frame([0, 0]))
            worker.stdin.close()
            count = rows_total * width
            ref = struct.unpack(f"<{count}f", worker.stdout.read(count * 4))
            assert worker.wait() == 0
            if not embedding:
                out = (c.c_float * count)()
                call("score_grouped", [H, c.POINTER(Group), c.c_size_t, F, c.c_size_t],
                     handle, (Group * len(groups))(*groups), len(groups), out, count)
                result.extend(out)
            if embedding:
                cosines = []
                for i in range(0, count, width):
                    a, b = ref[i:i + width], result[i:i + width]
                    cosines.append(sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b)))
                print(f"{rows_total} embeddings, min cosine {min(cosines):.9f}", flush=True)
                assert min(cosines) > .99999
            else:
                error = max(abs((ref[i+1]-ref[i]) - (result[i+1]-result[i])) for i in range(0, count, 2))
                print(f"{rows_total} rerank pairs, max log-odds difference {error:.8f}", flush=True)
                assert error < .01
    finally:
        lib.memoryh_ggml_close.argtypes = [H]
        lib.memoryh_ggml_close(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference_worker", type=Path)
    args = parser.parse_args()
    for embedding in [True, False]:
        verify(args.native.resolve(), args.reference_worker.resolve(), embedding)
