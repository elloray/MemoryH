"""Pinned original weights and tokenizers for the Qwen export tools."""
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

MODEL = "Yuanbao-Search/Yuanbao-Reranker-0.6B"
REVISION = "0101299a7937a016848d8d55b092f6e31cfa312d"

SOURCE_HASHES = {
    "config.json": "48d60f3a8b44c23dc5fc76a247ccfc3876cf011472eda340bc5d1588620c5938",
    "tokenizer_config.json": "397bdca5697f44ab70a567f196203e396fc904b1891bb79fc107e304fb3d8f2c",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "model.safetensors": "5518577ec411e854485f0424a67dd93729a17c1f9f500200f4ce3438ee3477e1",
}


EMBEDDING = (
    "Qwen/Qwen3-Embedding-0.6B",
    "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    {
        "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
        "model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
        "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
        "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    },
)


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def prepare_source(stage, preferred, model=MODEL, revision=REVISION, hashes=SOURCE_HASHES):
    for name, digest in hashes.items():
        local = preferred / name if preferred else None
        if local is None or not matches(local, digest):
            cached = try_to_load_from_cache(model, name, revision=revision)
            if isinstance(cached, str) and matches(Path(cached), digest):
                local = Path(cached)
            else:
                local = Path(
                    hf_hub_download(
                        model,
                        name,
                        revision=revision,
                        force_download=isinstance(cached, str),
                    )
                )
                if not matches(local, digest):
                    raise ValueError(f"{name} does not match {model}@{revision}")
        (stage / name).symlink_to(local.resolve())
