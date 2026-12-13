#!/usr/bin/env python3
"""Add mine_v2 to eval, rebuild the train pool with cl200, and report checks."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
EVAL_V1 = ROOT / "eval.jsonl"
EVAL_IDS_V1 = ROOT / "eval_ids.txt"
EVAL_V2 = ROOT / "eval_v2.jsonl"
EVAL_IDS_V2 = ROOT / "eval_ids_v2.txt"
TRAIN_ROWS = ROOT / "train_rows.jsonl"


def hid(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest(), 16)


def norm(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def ngrams(text, n=4):
    text = norm(text)
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(a, b):
    ga, gb = ngrams(a), ngrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def table(title, rows, keys):
    print(title)
    for key in keys:
        c = Counter(r.get(key, "") for r in rows)
        print(f"  {key}: {dict(c)}")
    print(f"  total: {len(rows)}")


def main():
    if EVAL_IDS_V2.exists():
        raise SystemExit(f"refusing to overwrite existing {EVAL_IDS_V2.name}")
    if not (SRC / "mine_v2.jsonl").exists():
        raise SystemExit("missing mine_v2.jsonl")
    if not (SRC / "cl200.json").exists():
        raise SystemExit("missing cl200.json")

    eval_v1 = load_jsonl(EVAL_V1)
    v1_ids = {r["id"] for r in eval_v1}
    mine = load_jsonl(SRC / "mine_v2.jsonl")
    cl200 = load_json(SRC / "cl200.json")

    # Validate mine rows and the combined eval.
    allowed_intent = {"answer", "lookup", "act", "build"}
    allowed_effort = {"none", "low", "high"}
    eval_v2 = list(eval_v1) + list(mine)
    seen_ids = set()
    seen_prompts = {}
    for index, row in enumerate(eval_v2, 1):
        if not isinstance(row, dict):
            raise SystemExit(f"eval row {index}: not an object")
        for key in ("id", "prompt", "intent", "effort", "language"):
            if key not in row:
                raise SystemExit(f"eval row {index}: missing {key}")
        if row["intent"] not in allowed_intent:
            raise SystemExit(f"eval row {row['id']}: bad intent {row['intent']}")
        if row["effort"] not in allowed_effort:
            raise SystemExit(f"eval row {row['id']}: bad effort {row['effort']}")
        if row["language"] not in {"en", "fr"}:
            raise SystemExit(f"eval row {row['id']}: bad language {row['language']}")
        if row["id"] in seen_ids:
            raise SystemExit(f"duplicate eval id {row['id']}")
        seen_ids.add(row["id"])
        key = norm(row["prompt"])
        if key in seen_prompts:
            raise SystemExit(f"duplicate eval prompt {row['id']} and {seen_prompts[key]}")
        seen_prompts[key] = row["id"]

    write_jsonl(EVAL_V2, eval_v2)
    with open(EVAL_IDS_V2, "w", encoding="utf-8") as fh:
        for row in eval_v2:
            fh.write(row["id"] + "\n")

    print("eval_v2 rows:", len(eval_v2))
    print("mine_v2 added rows:", len(mine))
    print("added intent counts:", dict(Counter(r["intent"] for r in mine)))
    print("added language counts:", dict(Counter(r["language"] for r in mine)))
    print("eval_v2 author counts:", dict(Counter(r.get("author", "") for r in eval_v2)))
    print("eval_v2 intent by author:")
    by_author = defaultdict(Counter)
    for row in eval_v2:
        by_author[row.get("author", "")][row.get("intent", "")] += 1
    for author in sorted(by_author):
        print(f"  {author}: {dict(by_author[author])}")

    old_train = load_jsonl(TRAIN_ROWS)
    eval_prompts = [r["prompt"] for r in eval_v2]
    dropped = defaultdict(list)
    pairs = []
    kept = []
    for row in old_train:
        best = (0.0, None)
        for ev in eval_v2:
            score = jaccard(row["prompt"], ev["prompt"])
            pairs.append((score, row["id"], ev["id"], row.get("author", ""), edge(row)))
            if score > best[0]:
                best = (score, ev["id"])
        if best[0] >= 0.5:
            dropped[row.get("source") or row.get("author", "unknown")].append(row["id"])
        else:
            kept.append(row)

    cl_kept = []
    cl_leak_dropped = []
    cl_dup_dropped = []
    seen = {norm(r["prompt"]) for r in eval_v2}
    for row in kept:
        seen.add(norm(row["prompt"]))
    for row in cl200:
        best = (0.0, None)
        for ev in eval_v2:
            score = jaccard(row["prompt"], ev["prompt"])
            pairs.append((score, row["id"], ev["id"], "claude_voice", edge(row)))
            if score > best[0]:
                best = (score, ev["id"])
        key = norm(row["prompt"])
        if best[0] >= 0.5:
            cl_leak_dropped.append(row["id"])
        elif key in seen:
            cl_dup_dropped.append(row["id"])
        else:
            seen.add(key)
            cl_kept.append(row)
    train_all = kept + cl_kept

    # Existing train rows are deduped against the eval prompts and each other.
    deduped = []
    seen2 = {norm(r["prompt"]): r["id"] for r in eval_v2}
    for row in train_all:
        key = norm(row["prompt"])
        if key in seen2:
            dropped[row.get("source") or row.get("author", "unknown")].append(row["id"])
            continue
        seen2[key] = row["id"]
        deduped.append(row)
    train_all = deduped

    write_jsonl(TRAIN_ROWS, train_all)
    val = [r for r in train_all if hid(r.get("group") or r["id"]) % 10 == 0]
    train = [r for r in train_all if hid(r.get("group") or r["id"]) % 10 != 0]

    print("cl200 kept:", len(cl_kept))
    print("cl200 dropped by leakage:", len(cl_leak_dropped), cl_leak_dropped)
    print("cl200 dropped exact duplicate:", len(cl_dup_dropped), cl_dup_dropped)
    print("train rows after leakage and dedupe:", len(train_all))
    print("validation rows:", len(val))
    print("train rows excluding validation:", len(train))
    print("dropped ids by source:")
    for source, ids in sorted(dropped.items()):
        print(f"  {source}: {len(ids)} {ids}")
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    print("top 10 similarity pairs:")
    for score, left, right, author, kind in pairs[:10]:
        print(f"  {left} {right} {score:.4f} ({author}, {kind})")
    print("exact duplicate check across eval_v2 and train:", "FAIL" if len(seen2) != len(eval_v2) + len(train_all) else 0)
    table("train composition after leakage", train, ["intent", "language", "slice", "author", "source"])
    table("validation composition", val, ["intent", "language", "slice", "author", "source"])
    print("cl200 kept ids:", [r["id"] for r in cl_kept])
    print("ai_relabel present:", (SRC / "ai_relabel.json").exists())


def edge(row):
    return "claude_voice" if row.get("source") == "claude_voice" else (row.get("source") or row.get("author", "unknown"))


if __name__ == "__main__":
    main()
