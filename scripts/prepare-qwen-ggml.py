# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.8.0", "transformers==4.53.3", "sentencepiece==0.2.1", "protobuf<5", "numpy<2.4"]
# ///
"""Convert the pinned HF weights and build a relocatable Metal or CUDA worker and in-process library."""

import argparse
import platform
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
BENCH = runpy.run_path(str(SCRIPTS / "benchmark-scann.py"))
SOURCE_ARCHIVE = "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b12779"
SOURCE_SHA = "5f211185da2b0588b5422f79c8d6c1c934f68932acdda569efde5edc5a8fb5b5"


def extract(archive, dest):
    dest.mkdir()
    subprocess.run(["tar", "-xzf", archive, "--strip-components=1", "-C", dest], check=True)


def prepare(args):
    if (platform.system(), platform.machine()) == ("Darwin", "arm64"):
        flags, extension = ["-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON"], "dylib"
    elif platform.system() == "Linux":
        flags, extension = ["-DGGML_CUDA=ON"], "so"
    else:
        raise SystemExit("The native worker requires Apple Silicon or Linux with the CUDA toolkit")
    default = "qwen-ggml-q8" if args.precision == "q8_0" else "qwen-ggml"
    out = (args.output or ROOT / "target" / default).resolve()
    if args.native_only and not all((out / name).is_file() for name in ("qwen-embedding.gguf", "yuanbao.gguf")):
        raise SystemExit("--native-only requires an existing directory with both GGUF models")
    out.mkdir(parents=True, exist_ok=True)
    cache = BENCH["DEPS"]
    fetch = BENCH["fetch"]
    source = cache / "llama-b12779-source.tar.gz"
    fetch(SOURCE_ARCHIVE, source, SOURCE_SHA)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        llama = stage / "llama"
        extract(source, llama)
        subprocess.run(["patch", "-p1", "-i", SCRIPTS / "qwen-ggml-b12779.patch"], cwd=llama, check=True)
        shutil.copyfile(SCRIPTS / "qwen-ggml.cpp", llama / "memoryh-ggml.cpp")
        with (llama / "CMakeLists.txt").open("a") as build:
            build.write("\nadd_executable(memoryh-ggml memoryh-ggml.cpp)\n"
                        "target_link_libraries(memoryh-ggml PRIVATE llama)\n"
                        "add_library(memoryh-ggml-ffi SHARED memoryh-ggml.cpp)\n"
                        "target_link_libraries(memoryh-ggml-ffi PRIVATE llama)\n"
                        "set_target_properties(memoryh-ggml-ffi PROPERTIES CXX_VISIBILITY_PRESET default)\n")
        cmake = ["uv", "run", "--no-project", "--with", "cmake==4.4.5", "--with", "ninja", "cmake"]
        build = stage / "build"
        subprocess.run([*cmake, "-S", llama, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                        "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", *flags,
                        *["-DLLAMA_BUILD_" + option + "=OFF" for option in
                          ("COMMON", "TOOLS", "TESTS", "EXAMPLES", "SERVER", "APP")]], check=True)
        subprocess.run([*cmake, "--build", build, "--target", "memoryh-ggml", "memoryh-ggml-ffi", "--parallel", "6"], check=True)
        worker = build / "bin/memoryh-ggml"
        ffi = next(build.rglob(f"libmemoryh-ggml-ffi.{extension}"))
        if args.native_only:
            worker.replace(out / worker.name)
            ffi.replace(out / ffi.name)
            return

        from qwen_weights import EMBEDDING, prepare_source
        for name in ("qwen-embedding", "yuanbao"):
            inputs = stage / name
            inputs.mkdir()
            if name == "qwen-embedding":
                prepare_source(inputs, args.encoder_source, *EMBEDDING)
            else:
                prepare_source(inputs, args.ranker_source)
            subprocess.run([sys.executable, llama / "convert_hf_to_gguf.py", inputs, "--outtype", args.precision,
                            "--outfile", stage / f"{name}.gguf"], check=True)
        for name, tokenizer_dir in (("qwen-embedding", "qwen"), ("yuanbao", "yuanbao")):
            (stage / f"{name}.gguf").replace(out / f"{name}.gguf")
            (out / tokenizer_dir).mkdir(exist_ok=True)
            shutil.copyfile(stage / name / "tokenizer.json", stage / "tokenizer.json")
            (stage / "tokenizer.json").replace(out / tokenizer_dir / "tokenizer.json")
        worker.replace(out / worker.name)
        ffi.replace(out / ffi.name)
        marker = stage / "memoryh-ggml-static-v1"
        marker.write_text(args.precision + "\n")
        marker.replace(out / marker.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--precision", choices=("q8_0", "f16"), default="q8_0")
    parser.add_argument("--native-only", action="store_true", help="Rebuild the native library and worker for existing GGUF models")
    parser.add_argument("--encoder-source", type=Path)
    parser.add_argument("--ranker-source", type=Path, default=ROOT / "target/yuanbao/source")
    prepare(parser.parse_args())
