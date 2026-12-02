"""Audit rendered evidence in zero-based LongMemEval-S retrieval checkpoints."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


# Alternate turns are equivalent only when they deliver the same quoted detail.
EVIDENCE = {
    76: [
        ("D10:6", "Bell Zephyr helmet for $120"),
        ("D0:2", "cost me $25"),
        ("D0:2 D9:6 D49:8", "were $40"),
    ],
    81: [
        ("D6:4", "Seattle International Film Festival"),
        ("D6:0 D6:2 D6:8 D6:10", "Austin Film Festival"),
        ("D33:0 D33:6", "Portland Film Festival"),
        ("D36:0 D36:2 D36:10", "AFI Fest"),
    ],
    88: [
        ("D7:0", "ordered one from Casper"),
        ("D28:0", "coffee table"),
        ("D44:0", "IKEA bookshelf"),
        ("D33:2", "wobbly leg on my kitchen table"),
    ],
    89: [
        ("D8:0", "bread recipe using sourdough starter"),
        ("D22:0", "whole wheat baguette"),
        ("D38:2", "bake a batch of cookies"),
        ("D40:0", "chocolate cake"),
    ],
    98: [
        ("D26:0", "Art Gallery"),
        ("D26:0", "The Evolution of Street Art"),
        ("D44:0", "guided tour at the History Museum"),
        ("D8:0", "Art Afternoon"),
        ("D42:2", "Women in Art"),
    ],
    102: [
        ("D13:0 D13:4 D13:6 D30:6", "Fitbit Versa 3"),
        ("D40:0 D40:8 D40:10", "nebulizer"),
        ("D30:0", "Accu-Chek Aviva Nano"),
        ("D14:2 D14:4", "Phonak"),
    ],
    106: [
        ("D6:0", "emerald earrings"),
        ("D33:0", "silver necklace"),
        ("D36:0", "engagement ring"),
    ],
    118: [
        ("D9:4", "12 rare figurines"),
        ("D17:4", "25 rare coins"),
        ("D9:10 D12:0", "57 rare records"),
        ("D11:0", "5 books"),
    ],
}

FACTS = {
    89: [("D22:0", "baguette"), ("D40:0", "chocolate cake")],
    106: [("D6:0", "earrings"), ("D33:0", "necklace"), ("D36:0", "engagement ring")],
}

ROW = re.compile(r"^\[(D\d+:\d+) \| (?:anchor|context)\] ", re.MULTILINE)


def missing(expected, texts):
    return [
        f"{ids} {phrase}"
        for ids, phrase in expected
        if not any(
            phrase.casefold() in text.casefold()
            for source in ids.split()
            for text in texts.get(source, ())
        )
    ]


def audit(index, result):
    delivered = defaultdict(list)
    for block in result["delivery_blocks"]:
        text = block["text"]
        rows = list(ROW.finditer(text))
        for pos, row in enumerate(rows):
            if row[1] not in block["source_ids"]:
                raise ValueError(f"{row[1]} missing from block provenance")
            end = rows[pos + 1].start() if pos + 1 < len(rows) else len(text)
            delivered[row[1]].append(text[row.end() : end])
    ids = [row["id"] for row in result["results"]]
    return {
        "missing_text": missing(EVIDENCE[index], delivered),
        "missing_facts": missing(FACTS.get(index, ()), result["profile"]["inventory_facts"]),
        "distractors": sorted(key for key in delivered if index == 106 and key.startswith("D16:")),
        "unique_results": len(set(ids)),
        "results": len(ids),
        "blocks": len(result["delivery_blocks"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with 000.json style checkpoints")
    parser.add_argument("indices", type=int, nargs="*", help="default: all eight regression cases")
    args = parser.parse_args()
    failed = False
    for index in args.indices or EVIDENCE:
        path = args.directory / f"{index:03d}.json"
        with path.open() as stream:
            report = audit(index, json.load(stream))
        print(f"{index:03d} {json.dumps(report, ensure_ascii=False)}")
        failed |= any(report[key] for key in ("missing_text", "missing_facts", "distractors"))
        failed |= report["results"] != 20 or report["unique_results"] != 20
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
