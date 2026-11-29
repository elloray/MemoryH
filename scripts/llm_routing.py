"""Generation settings shared by native benchmark launchers and checkpoint manifests."""

import hashlib
import json
import os


def needs_bundled_splitter():
    if os.environ.get("MEMORYH_LLM_BASE_URL"):
        return False
    reasoner = os.environ.get("MEMORYH_REASONER_BASE_URL")
    return not all(
        os.environ.get(f"MEMORYH_{role}_BASE_URL")
        or role in ("PLAN", "FOLLOWUP") and reasoner
        for role in ("PLAN", "FOLLOWUP", "INVENTORY", "DISTILL")
    )


def routing_manifest():
    # Compare routing on resume without persisting endpoints, API keys or headers.
    settings = {
        key: os.environ[key]
        for group in ("LLM", "REASONER", "PLAN", "FOLLOWUP", "INVENTORY", "DISTILL", "EMBED", "RERANK")
        for field in ("BASE_URL", "MODEL", "DIALECT", "OUTPUT_MODE", "RESOURCE",
                      "REASONING_EFFORT", "MAX_COMPLETION_TOKENS")
        if (key := f"MEMORYH_{group}_{field}") in os.environ
    }
    for key in ("MEMORYH_DISTILL_CONCURRENCY", "MEMORYH_INVENTORY_CONCURRENCY"):
        if key in os.environ:
            settings[key] = os.environ[key]
    if not settings:
        return {}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return {"llm_routing_sha256": digest}
