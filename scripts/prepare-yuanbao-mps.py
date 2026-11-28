# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.8.0", "transformers==4.53.3", "onnx==1.19.1", "onnxruntime==1.23.2", "numpy<2.4"]
# ///
"""Build a native Metal scoring worker and trace the same FP16 head as the ONNX export."""

import argparse
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

# Unsupported model ops must fail visibly.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


class CachedDecisionHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.backbone = head.backbone
        self.register_buffer("decision_weights", head.decision_weights)

    def causal_inputs(self, ids, past):
        steps = torch.arange(ids.shape[1], device=ids.device) + past
        keys = torch.arange(past + ids.shape[1], device=ids.device)
        # Padding is on the right. No valid query can attend a padded key.
        blocked = keys[None, :] > steps[:, None]
        bias = (
            blocked.to(self.decision_weights.dtype)
            * torch.finfo(self.decision_weights.dtype).min
        )
        return steps, {"full_attention": bias[None, None]}

    def prefill(self, ids):
        steps, mask = self.causal_inputs(ids, 0)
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


def prepare(source_dir, output):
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
        exporter.prepare_source(source, source_dir)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            source,
            torch_dtype=torch.float16,
            attn_implementation="eager",
            local_files_only=True,
        ).eval()
        labels = [tokenizer.encode(s, add_special_tokens=False) for s in ("no", "yes")]
        if any(len(label) != 1 for label in labels):
            raise RuntimeError("expected single-token decision labels")
        head = (
            exporter.DecisionHead(model, [label[0] for label in labels])
            .eval()
            .to("mps")
        )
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
            traced.save(str(stage / "yuanbao-mps-v2.pt"))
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
                str(stage / "yuanbao-mps-v2"),
            ],
            check=True,
        )
        for name in ("yuanbao-mps-v2.pt", "yuanbao-mps-v2"):
            (stage / name).replace(output / name)
    print(
        f"Prepared {exporter.MODEL}@{exporter.REVISION} for Metal in {output}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
