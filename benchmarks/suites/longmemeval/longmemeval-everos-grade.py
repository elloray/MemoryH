import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
"""Score new MemoryH Top20 checkpoints with EverOS's published LongMemEval prompts."""

import ast
import fcntl
import hashlib
import json
import os
import time
from functools import cache
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from longmemeval_everos_common import (
    DATA,
    OUT,
    SOURCE_HASHES,
    SHA,
    UP,
    load_adapter,
    put,
    read,
)

adapter = load_adapter()

ANSWER = "gpt-5.6-terra"
JUDGE = "gpt-4o-mini-2024-07-18"
KEY = Path.home() / ".config/memoryh/longmemeval-api-key"
ENDPOINT = "https://api.openai.com/v1/chat/completions"
CONFIG = {
    "answer": ANSWER,
    "reasoning_effort": "xhigh",
    "answer_temperature": "provider default 1; API rejects 0",
    "answer_max_completion_tokens": 32768,
    "judge": JUDGE,
    "judge_temperature": 0,
    "judge_runs": 1,
    "top_k": 20,
    "include_profile": False,
    "official_speaker_aliases": True,
    "official_source_sha256": SOURCE_HASHES,
}

# Reuse the exact final-answer extractor from the verified EverOS runner.
source = ast.parse((UP / "run.py").read_text())
extract_node = next(
    n
    for n in source.body
    if isinstance(n, ast.FunctionDef) and n.name == "_extract_final_answer"
)
ns = {}
exec(  # noqa: S102 -- only the checksum-pinned upstream final-answer function.
    compile(
        ast.Module(body=[extract_node], type_ignores=[]), str(UP / "run.py"), "exec"
    ),
    ns,
)
extract = ns["_extract_final_answer"]


@cache
def api_key():
    return KEY.read_text().strip()


def call(model, messages, **extra):
    request = Request(
        ENDPOINT,
        data=json.dumps(dict(model=model, messages=messages, **extra)).encode(),
        headers={"Authorization": "Bearer " + api_key(), "Content-Type": "application/json"},
    )
    for attempt in range(5):
        try:
            with urlopen(request, timeout=300 if model == ANSWER else 120) as response:
                body = json.load(response)
            choice = body["choices"][0]
            if body["model"] != model or choice["finish_reason"] != "stop":
                raise RuntimeError(
                    f"Unexpected model or finish condition: {body['model']}, {choice['finish_reason']}"
                )
            return (
                choice["message"]["content"],
                body["usage"],
                body.get("system_fingerprint"),
            )
        except HTTPError as e:
            try:
                body = json.loads(e.read())
            except ValueError:
                body = None
            details = body.get("error") if isinstance(body, dict) else None
            code = details.get("code") if isinstance(details, dict) else None
            if (
                e.code not in (408, 409, 429, 500, 502, 503, 504)
                or code == "insufficient_quota"
                or attempt == 4
            ):
                raise RuntimeError(
                    f"OpenAI {model}: HTTP {e.code}, {code}"
                ) from None
            retry = e.headers.get("Retry-After", "")
            time.sleep(
                max(
                    2**attempt,
                    float(retry) if retry.replace(".", "", 1).isdigit() else 0,
                )
            )
        except (TimeoutError, URLError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def reader_prompt(unit, row, evidence):
    qa = unit["qa"][0]
    a, b = adapter.speakers_of(unit)
    if "delivery_blocks" in row:
        episodes = "\n\n".join(block["text"] for block in evidence)
    else:
        episodes = "\n\n".join(
            f"{h['created_at']}: {h['memory']}\n---" for h in evidence
        )
    context = adapter.CONTEXT_TEMPLATE.format(
        speaker_a=a, speaker_b=b, episodes=episodes
    )
    date = qa["question_date"]
    return adapter.ANSWER_PROMPT.format(
        context=context,
        current_date_line=f"Current Date: {date}\n" if date else "",
        question=qa["question"],
    )


def baseline_directory():
    setting = os.environ.get("MEMORYH_EVEROS_BASELINE")
    path = Path(setting).expanduser().resolve() if setting else None
    pin = OUT / "qa-baseline.json"
    if pin.exists():
        frozen = read(pin)
        if setting and str(path) != frozen:
            raise ValueError("QA baseline changed for this run")
        path = Path(frozen) if frozen else None
    if path:
        if path == OUT or read(path / "qa-config.json") != CONFIG:
            raise ValueError("expected a separate baseline with the same reader and judge configuration")
        if read(path / "retrieval-config.json")["data_sha256"] != SHA:
            raise ValueError("baseline dataset mismatch")
    if not pin.exists():
        put(pin, str(path) if path else None)
    return path


def matching_checkpoint(path, expected):
    if path.is_file():
        row = read(path)
        if all(row.get(field) == value for field, value in expected.items()):
            return row
    return None


def matching_judgment(path, expected, answer_hash):
    row = matching_checkpoint(path, expected)
    if (row and row.get("label") in ("CORRECT", "WRONG")
            and row.get("answer_sha256", answer_hash) == answer_hash):
        return row
    return None


def grade(unit, row, baseline=None):
    index = unit["index"]
    qa = unit["qa"][0]
    qid = qa["question_id"]
    filename = f"{index:03}.json"
    if row["index"] != index or row["question_id"] != qid:
        raise ValueError("retrieval checkpoint does not match dataset")
    search_error = row.get("search_error")
    if search_error and (row["results"] or row.get("delivery_blocks")):
        raise ValueError("failed search contains evidence")
    answer_path = OUT / "answers" / filename
    judgment_path = OUT / "judgments" / filename
    if judgment_path.exists() and not answer_path.exists():
        raise ValueError(f"missing answer for saved judgment {index}")
    evidence = row.get("delivery_blocks", row["results"])
    source_hash = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    prompt = reader_prompt(unit, row, evidence) if evidence else None
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest() if prompt is not None else None
    identity = {"index": index, "question_id": qid, "search_error": search_error}
    reader = dict(identity, model=ANSWER, prompt_sha256=prompt_hash)
    cached = None
    if baseline and prompt_hash and not judgment_path.exists():
        cached = matching_checkpoint(baseline / "answers" / filename, reader)
        if cached and (not isinstance(cached.get("final_answer"), str) or not cached["final_answer"].strip()):
            raise ValueError("empty baseline answer")
    if answer_path.exists():
        answer = matching_checkpoint(answer_path, dict(reader, evidence_sha256=source_hash))
        if answer is None:
            raise ValueError("incompatible answer checkpoint")
    elif cached is not None:
        answer = dict(cached, evidence_sha256=source_hash, reused_from=str(baseline))
        put(answer_path, answer)
    else:
        usage, fingerprint = {}, None
        if prompt is not None:
            raw, usage, fingerprint = call(
                ANSWER,
                [{"role": "user", "content": prompt}],
                reasoning_effort="xhigh",
                max_completion_tokens=32768,
            )
            answer_text = extract(raw)
            if not answer_text or not answer_text.strip():
                raise ValueError("empty reader answer")
        else:
            answer_text = (
                "[SEARCH_FAILED]" if search_error else adapter.EMPTY_RETRIEVAL_MARKER
            )
        answer = {
            "index": index,
            "question_id": qid,
            "model": ANSWER,
            "final_answer": answer_text,
            "evidence_sha256": source_hash,
            "prompt_sha256": prompt_hash,
            "usage": usage,
            "fingerprint": fingerprint,
        }
        if search_error:
            answer["search_error"] = search_error
        put(answer_path, answer)
    answer_hash = hashlib.sha256(answer["final_answer"].encode()).hexdigest()
    judge = dict(identity, category=qa["category"], judge=JUDGE, answer_prompt_sha256=prompt_hash)
    if judgment_path.exists():
        old = matching_judgment(judgment_path, judge, answer_hash)
        if old is None:
            raise ValueError(f"incompatible judgment checkpoint {index}")
        return old
    if cached is not None and answer["final_answer"] == cached["final_answer"]:
        old = matching_judgment(baseline / "judgments" / filename, judge, answer_hash)
        if old is not None:
            return dict(old, answer_sha256=answer_hash, reused_from=str(baseline))
    if search_error or answer["final_answer"] == adapter.EMPTY_RETRIEVAL_MARKER:
        verdict, usage, fingerprint = "WRONG", {}, None
    else:
        prompt = adapter.JUDGE_USER_PROMPT.format(
            question=qa["question"],
            golden_answer=qa["answer"],
            generated_answer=answer["final_answer"],
        )
        clause = adapter.leniency_clause(qa)
        if clause:
            prompt = f"{clause}\n\n{prompt}"
        for _ in range(4):
            raw, usage, fingerprint = call(
                JUDGE,
                [
                    {"role": "system", "content": adapter.JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            verdict = adapter.parse_judge_label(raw)
            if verdict is not None:
                break
        else:
            raise ValueError("Four unreadable judgments")
    return {
        "index": index,
        "question_id": qid,
        "category": qa["category"],
        "label": verdict,
        "judge": JUDGE,
        "usage": usage,
        "fingerprint": fingerprint,
        "answer_prompt_sha256": answer["prompt_sha256"],
        "answer_sha256": answer_hash,
        **({"search_error": search_error} if search_error else {}),
    }


def main():
    cfg = OUT / "qa-config.json"
    if cfg.exists() and read(cfg) != CONFIG:
        raise ValueError("QA configuration changed")
    put(cfg, CONFIG)
    baseline = baseline_directory()
    units = adapter.load_units(str(DATA))
    if len(units) != 500:
        raise ValueError("expected 500 units")
    answers_reused = judgments_reused = 0
    correct, counts, hits = 0, Counter(), Counter()
    for unit in units:
        index = unit["index"]
        rank = OUT / "retrieval" / f"{index:03}.json"
        dst = OUT / "judgments" / f"{index:03}.json"
        while not rank.exists():
            time.sleep(4)
        judged = grade(unit, read(rank), baseline)
        if not dst.exists():
            put(dst, judged)
        answers_reused += bool(read(OUT / "answers" / dst.name).get("reused_from"))
        judgments_reused += bool(judged.get("reused_from"))
        cat = judged["category"]
        correct += judged["label"] == "CORRECT"
        hits[cat] += judged["label"] == "CORRECT"
        counts[cat] += 1
        summary = {
            "total": 500,
            "answers_reused": answers_reused,
            "judgments_reused": judgments_reused,
            "graded": index + 1,
            "correct": correct,
            "complete": index == 499,
            "by_category": {
                c: {"correct": hits[c], "graded": counts[c]} for c in counts
            },
        }
        if summary["complete"]:
            summary.update(
                accuracy_percent=correct / 5,
                everos_reference_percent=94.0,
                difference_pp=round(correct / 5 - 94, 1),
                strictly_exceeds_reference=correct > 470,
            )
        put(OUT / "score.json", summary)
        print(f"{index + 1}/500 judged, {correct} correct", flush=True)


if __name__ == "__main__":
    with (OUT / "qa.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
