"""Official LongMemEval-S cleaned dataset loading and session-level evaluation helpers."""

import hashlib
import importlib.util
import json
from pathlib import Path

DATA_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
SCORER_SHA256 = "c98b8d1096877a15aa755c9de44fe33c195298466a2eb6f3c0f9f6bde8c72349"


def read_data(path: Path):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != DATA_SHA256:
        raise ValueError("数据文件与官方 LongMemEval-S cleaned 英文版的固定版本不符")
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def load_official_scorer(path: Path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCORER_SHA256:
        raise ValueError("eval_utils.py 与固定版本的官方评分脚本不符")
    spec = importlib.util.spec_from_file_location("longmemeval_official_scorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_retrieval


def official_corpus(entry: dict):
    texts, labels = [], []
    for session_id, session in zip(
        entry["haystack_session_ids"], entry["haystack_sessions"], strict=True
    ):
        user_turns = [turn for turn in session if turn["role"] == "user"]
        texts.append(" ".join(turn["content"] for turn in user_turns))
        if "answer" in session_id and all(not turn["has_answer"] for turn in user_turns):
            session_id = session_id.replace("answer", "noans")
        labels.append(session_id)
    return texts, labels


def generation_entry(entry: dict, positions: list[int]):
    texts, labels = official_corpus(entry)
    source_ids = entry["haystack_session_ids"]
    selected_ids = {source_ids[position] for position in positions}
    selected = [
        position
        for position, session_id in enumerate(source_ids)
        if session_id in selected_ids
    ]
    exported = {
        key: entry[key]
        for key in ("question_id", "question_type", "question", "answer", "question_date")
    }
    for key in ("haystack_dates", "haystack_session_ids", "haystack_sessions"):
        exported[key] = [entry[key][position] for position in selected]
    exported["retrieval_results"] = {
        "ranked_items": [
            {
                "corpus_id": labels[i],
                "text": texts[i],
                "timestamp": entry["haystack_dates"][i],
            }
            for i in positions
        ],
    }
    return exported


def export_generation_input(entries, results, method: str, path: Path):
    with path.open("w", encoding="utf-8") as output:
        for entry, result in zip(entries, results, strict=True):
            print(
                json.dumps(
                    generation_entry(entry, result["methods"][method]["positions"]),
                    ensure_ascii=False,
                ),
                file=output,
            )
