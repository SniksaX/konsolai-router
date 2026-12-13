#!/usr/bin/env python3
"""Read-only label-policy tables for the lab split."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent


def hid(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest(), 16)


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def table(title, rows):
    print(f"\n{title}")
    print("author       intent    n   high_effort  needs_memory  continues")
    for author in sorted({r["author"] for r in rows}):
        for intent in ["answer", "lookup", "act", "build"]:
            subset = [r for r in rows if r.get("author") == author and r.get("intent") == intent]
            if not subset:
                continue
            n = len(subset)
            high = sum(1 for r in subset if r.get("effort") == "high") / n
            mem = sum(1 for r in subset if r.get("needs_memory")) / n
            cont = sum(1 for r in subset if r.get("continues_session")) / n
            print(f"{author:<12} {intent:<8} {n:>3}   {high:.4f}       {mem:.4f}        {cont:.4f}")


def main():
    train_rows = load_jsonl(ROOT / "train_rows.jsonl")
    train = [r for r in train_rows if hid(r.get("group") or r["id"]) % 10 != 0]
    eval_rows = load_jsonl(ROOT / "eval.jsonl")
    table("train by author and intent, n=398 unique train rows", train)
    table("eval by author and intent, n=71", eval_rows)
    print("\neval author totals:", dict(Counter(r.get("author", "") for r in eval_rows)))
    print("train author totals:", dict(Counter(r.get("author", "") for r in train)))

    source = {}
    for name in ("all.json", "ai.json"):
        for row in load_json(SRC / name):
            source[row["id"]] = row
    blind = []
    with open(SRC / "blind2.tsv", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                blind.append(line.rstrip("\n").split("\t")[0])
    labels = {}
    with open(SRC / "blind_labels.tsv", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                parts = line.rstrip("\n").split("\t")
                labels[parts[0]] = parts
    print("\nblind effort distribution by human intent, human versus AI labels, n=58")
    print("intent    n   human_none human_low human_high   ai_none ai_low ai_high")
    by_intent = defaultdict(list)
    for bid in blind:
        lab = labels.get(bid)
        if not lab or lab[1] == "?":
            continue
        src = source[bid]
        by_intent[lab[1]].append((lab[2], src.get("effort")))
    for intent in ["answer", "lookup", "act", "build"]:
        vals = by_intent.get(intent, [])
        if not vals:
            continue
        hc = Counter(x[0] for x in vals)
        ac = Counter(x[1] for x in vals)
        print(f"{intent:<8} {len(vals):>3}   {hc.get('none',0):>10} {hc.get('low',0):>9} {hc.get('high',0):>10}   {ac.get('none',0):>7} {ac.get('low',0):>6} {ac.get('high',0):>7}")


if __name__ == "__main__":
    main()
