# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.8.0", "transformers==4.53.3", "onnx==1.19.1", "onnxruntime==1.23.2", "numpy<2.4"]
# ///
"""Build a pooled Qwen embedding or prefix-cached Yuanbao SDPA worker for Metal."""

import argparse
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

# Unsupported model ops must fail visibly.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, DynamicCache


class CachedDecisionHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.backbone = head.backbone
        self.register_buffer("decision_weights", head.decision_weights)

    def causal_inputs(self, ids, past):
        steps = torch.arange(ids.shape[1], device=ids.device) + past
        keys = torch.arange(past + ids.shape[1], device=ids.device)
        # Padding is on the right. No valid query can attend a padded key.
        allowed = keys[None, :] <= steps[:, None]
        return steps, {"full_attention": allowed[None, None]}

    def prefill(self, ids):
        steps = torch.arange(ids.shape[1], device=ids.device)
        mask = {"full_attention": None}
        output = self.backbone(
            ids,
            attention_mask=mask,
            position_ids=steps[None],
            cache_position=steps,
            use_cache=True,
        )
        return tuple(t for layer in output.past_key_values for t in layer)

    def score_suffix(self, ids, lengths, prefix):
        steps, mask = self.causal_inputs(ids, prefix[0].shape[-2])
        cache = DynamicCache(
            (k.expand(ids.shape[0], -1, -1, -1), v.expand(ids.shape[0], -1, -1, -1))
            for k, v in zip(prefix[::2], prefix[1::2])
        )
        hidden = self.backbone(
            ids,
            attention_mask=mask,
            position_ids=steps[None],
            cache_position=steps,
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        last = (lengths - 1)[:, None, None].expand(-1, 1, hidden.shape[-1])
        return torch.nn.functional.linear(
            hidden.gather(1, last).squeeze(1), self.decision_weights
        ).float()


class EmbeddingHead(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, ids, lengths):
        # Right padding is after every valid causal query. No KV cache is needed.
        hidden = self.backbone(
            ids, attention_mask={"full_attention": None}, use_cache=False
        ).last_hidden_state
        last = hidden[torch.arange(ids.shape[0], device=ids.device), lengths - 1]
        return torch.nn.functional.normalize(last.float(), dim=-1)


def trace_embedding(exporter, source, preferred, destination):
    exporter.prepare_source(
        source,
        preferred,
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        {
            "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
            "model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
        },
    )
    backbone = (
        AutoModel.from_pretrained(
            source,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .eval()
        .to("mps")
    )
    head = EmbeddingHead(backbone).eval()
    with torch.inference_mode():
        ids = torch.tensor([[50, 51, 52], [90, 91, 0]], device="mps")
        lengths = torch.tensor([3, 2], device="mps")
        traced = torch.jit.trace(head, (ids, lengths), check_trace=False)
        for width, sizes in [(1, [1]), (17, [2, 17, 9]), (129, [129, 64])]:
            ids = torch.arange(width, device="mps")[None].expand(len(sizes), -1)
            actual = traced(ids, torch.tensor(sizes, device="mps"))
            for i, n in enumerate(sizes):
                reference = backbone(
                    ids[i : i + 1, :n], use_cache=False
                ).last_hidden_state[:, -1]
                torch.testing.assert_close(
                    actual[i : i + 1],
                    torch.nn.functional.normalize(reference.float(), dim=-1),
                    atol=0.002,
                    rtol=0.02,
                )
        traced.save(str(destination))


def trace_ranker(exporter, source, source_dir, destination):
    exporter.prepare_source(source, source_dir)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    labels = [tokenizer.encode(s, add_special_tokens=False) for s in ("no", "yes")]
    if any(len(label) != 1 for label in labels):
        raise RuntimeError("expected single-token decision labels")
    head = exporter.DecisionHead(model, [label[0] for label in labels]).eval().to("mps")
    del model

    def batch(texts):
        sample = tokenizer(texts, padding=True, return_tensors="pt")
        return sample.input_ids.to("mps"), sample.attention_mask.to("mps")

    with torch.inference_mode():
        cached = CachedDecisionHead(head).eval()
        prefix, _ = batch(["Shared query"])
        ids, mask = batch(["once", "second example"])
        traced = torch.jit.trace_module(
            cached,
            {
                "prefill": (prefix,),
                "score_suffix": (ids, mask.sum(-1), cached.prefill(prefix)),
            },
            check_trace=False,
        )
        for query, texts in [
            ("A", ["one"]),
            (
                "A different and longer shared prefix",
                ["short", "a much longer text", "third"],
            ),
        ]:
            prefix, _ = batch([query])
            ids, mask = batch(texts)
            rows = len(texts)
            full_ids = torch.cat((prefix.expand(rows, -1), ids), dim=1)
            full_mask = torch.cat(
                (torch.ones_like(prefix).expand(rows, -1), mask), dim=1
            )
            actual = traced.score_suffix(ids, mask.sum(-1), traced.prefill(prefix))
            torch.testing.assert_close(
                actual, head(full_ids, full_mask), atol=0.08, rtol=0.01
            )
        traced.save(str(destination))


def prepare(source_dir, output, embedding=False):
    spec = importlib.util.spec_from_file_location(
        "yuanbao_export", Path(__file__).with_name("export-yuanbao.py")
    )
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal device unavailable")
    output.mkdir(parents=True, exist_ok=True)
    torch_dir = Path(torch.__file__).resolve().parent
    lib = torch_dir / "lib"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        source = stage / "source"
        source.mkdir()
        if embedding:
            name = "qwen-embedding-mps"
            trace_embedding(exporter, source, source_dir, stage / f"{name}.pt")
        else:
            name = "yuanbao-mps-sdpa"
            trace_ranker(exporter, source, source_dir, stage / f"{name}.pt")
        subprocess.run(
            [
                "xcrun",
                "clang++",
                "-std=c++17",
                "-O2",
                "-I",
                str(torch_dir / "include"),
                "-I",
                str(torch_dir / "include/torch/csrc/api/include"),
                str(Path(__file__).with_name("yuanbao-mps.cpp")),
                "-L",
                str(lib),
                "-ltorch",
                "-ltorch_cpu",
                "-lc10",
                "-Wl,-rpath," + str(lib),
                "-o",
                str(stage / name),
            ],
            check=True,
        )
        executable = f"{name}-v2" if embedding else name
        (stage / f"{name}.pt").replace(output / f"{executable}.pt")
        (stage / name).replace(output / executable)
    print(
        f"Prepared {name} for Metal in {output}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--embedding", action="store_true", help="build Qwen3 embedding worker"
    )
    args = parser.parse_args()
    prepare(args.source, args.output, args.embedding)
