#!/usr/bin/env python3
"""Build the frozen router split and human-versus-AI agreement report."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAB = ROOT
SRC = ROOT.parent
EVAL_IDS = LAB / "eval_ids.txt"
EVAL = LAB / "eval.jsonl"
TRAIN_ROWS = LAB / "train_rows.jsonl"
AGREEMENT = LAB / "agreement.md"
BLIND_UNSURE_LINES = {13, 51, 56}


def hid(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest(), 16)


def load_json(name):
    with open(SRC / name, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise SystemExit(f"{name}: expected a JSON array")
    return data


def load_tsv(name):
    rows = []
    with open(SRC / name, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                rows.append(line.split("\t"))
    return rows


def norm_prompt(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def ngrams(text, n=4):
    text = norm_prompt(text)
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(a, b):
    ga, gb = ngrams(a), ngrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def counts(rows, keys):
    out = {}
    for key in keys:
        bucket = {}
        for row in rows:
            value = row.get(key, "")
            bucket[value] = bucket.get(value, 0) + 1
        out[key] = bucket
    return out


def print_counts(name, rows, keys):
    print(f"{name}: {len(rows)}")
    for key, bucket in counts(rows, keys).items():
        print(f"  {key}: {bucket}")


def main():
    if EVAL_IDS.exists():
        raise SystemExit(f"refusing to overwrite existing {EVAL_IDS.name}")

    me_rows = load_json("me.json")
    all_rows = load_json("all.json")
    ai_rows = load_json("ai.json")
    blind_rows = load_tsv("blind2.tsv")
    label_rows = load_tsv("blind_labels.tsv")

    # Source lookup for blind prompts and AI labels.
    source = {}
    for row in me_rows + all_rows + ai_rows:
        source[row["id"]] = row
    blind_labels = {r[0]: r for r in label_rows}

    # A medium effort is not in the router schema (see lab/router_spec.md).
    # Never edit the source files; mark the derived rows unsure.
    medium_ids = []
    me_derived = []
    for row in me_rows:
        row = dict(row)
        row.setdefault("author", "me")
        if row.get("effort") == "medium":
            row["unsure"] = True
            medium_ids.append(row["id"])
        me_derived.append(row)

    all_me = []
    all_drafted = []
    for row in all_rows:
        row = dict(row)
        if row.get("author") == "me":
            all_me.append(row)
        else:
            all_drafted.append(row)

    # Blind rows: real labels become human-labelled candidates. Rows 13, 51 and
    # 56 are marked unsure; skipped rows keep their AI label and stay train only.
    blind = []
    for index, fields in enumerate(blind_rows, 1):
        bid, prompt = fields[0], fields[1]
        prev = fields[2] if len(fields) > 2 else ""
        labels = blind_labels.get(bid)
        if labels is None:
            raise SystemExit(f"missing blind label for {bid}")
        intent = labels[1]
        unsure = index in BLIND_UNSURE_LINES
        rec = {
            "id": bid,
            "prompt": prompt,
            "intent": labels[1],
            "effort": labels[2],
            "needs_memory": labels[3].lower() == "true",
            "continues_session": labels[4].lower() == "true",
            "language": labels[5],
            "label_by": "me",
            "source_index": index,
            "unsure": unsure,
        }
        if prev:
            rec["prev_turn"] = prev
        src = source.get(bid)
        if src is None:
            raise SystemExit(f"blind prompt id not found in sources: {bid}")
        rec["ai_label"] = {k: src.get(k) for k in ("intent", "effort", "needs_memory", "continues_session", "language")}
        rec["ai_author"] = src.get("author", "")
        rec["slice"] = src.get("slice", "")
        rec["author"] = src.get("author", "")
        rec["tags"] = src.get("tags", [])
        blind.append(rec)

    real_blind = [r for r in blind if r["intent"] != "?"]
    eval_blind = [r for r in real_blind if not r.get("unsure")]
    removed_ids = {r["id"] for r in eval_blind}

    # Pool A: user rows, split by group.
    pool_a = me_derived + all_me
    pool_a = [r for r in pool_a if not r.get("unsure")]
    train_a = []
    eval_a = []
    for row in pool_a:
        group = row.get("group") or row["id"]
        if hid(group) % 2 == 0:
            eval_a.append(row)
        else:
            train_a.append(row)

    # Train sources: pool A train rows plus all user rows that were not in pool A
    # because they are unsure, plus drafted and synthetic rows. Every eval pool B
    # prompt id is removed from the drafted and synthetic sources.
    eval_ids = {r["id"] for r in eval_a}
    train_me = [dict(r) for r in train_a]
    for row in me_derived + all_me:
        if row.get("unsure") and row["id"] not in eval_ids:
            train_me.append(dict(row))
    train_drafted = [dict(r) for r in all_drafted if r["id"] not in removed_ids]
    train_ai = [dict(r) for r in ai_rows if r["id"] not in removed_ids]

    eval_rows = []
    for row in eval_a:
        item = dict(row)
        item["label_by"] = "me"
        item["prompt_author"] = "user"
        item["split"] = "eval"
        eval_rows.append(item)
    for row in eval_blind:
        item = dict(row)
        item["prompt_author"] = "ai"
        item["split"] = "eval"
        eval_rows.append(item)

    # Every non-eval blind row remains in the sources with its AI label. The
    # skipped and unsure rows therefore stay train only and are not appended a
    # second time.
    train_all = []
    for row in train_me + train_drafted + train_ai:
        item = dict(row)
        item["split"] = "train"
        train_all.append(item)

    # Leakage filter against every eval prompt.
    pairs = []
    dropped_by_source = {}
    keep = []
    for row in train_all:
        best = (0.0, None)
        for ev in eval_rows:
            score = jaccard(row["prompt"], ev["prompt"])
            pairs.append((score, row["id"], ev["id"], row.get("author", "")))
            if score > best[0]:
                best = (score, ev["id"])
        if best[0] >= 0.5:
            src = row.get("author", "") or "unknown"
            dropped_by_source.setdefault(src, []).append(row["id"])
        else:
            keep.append(row)
    train_all = keep

    # Exact duplicate prompts after the leakage filter. Keep eval rows and drop
    # later train duplicates, then report the check.
    seen = {}
    deduped = []
    duplicate_drops = []
    for row in eval_rows:
        key = norm_prompt(row["prompt"])
        seen.setdefault(key, []).append(row["id"])
    for row in train_all:
        key = norm_prompt(row["prompt"])
        if key in seen:
            duplicate_drops.append(row["id"])
            continue
        seen[key] = [row["id"]]
        deduped.append(row)
    train_all = deduped

    val_rows = [r for r in train_all if hid(r.get("group") or r["id"]) % 10 == 0]
    train_rows = [r for r in train_all if hid(r.get("group") or r["id"]) % 10 != 0]

    write_jsonl(EVAL, eval_rows)
    write_jsonl(TRAIN_ROWS, train_all)
    with open(EVAL_IDS, "w", encoding="utf-8") as fh:
        for row in eval_rows:
            fh.write(row["id"] + "\n")

    # Agreement report over all real blind labels, including unsure rows.
    fields = ["intent", "effort", "language", "needs_memory", "continues_session"]
    lines = ["# Human and AI label agreement", "", f"n: {len(real_blind)} blind rows with a real label", "", "The three rows marked unsure (13, 51, 56) are included in these counts. Rows 28 and 45 are skipped and excluded.", "", "## Agreement", "", "| field | n | agreement |", "|---|---|---|"]
    disagree = {}
    for field in fields:
        same = 0
        for row in real_blind:
            ai = row["ai_label"].get(field)
            human = row.get(field)
            if field in ("needs_memory", "continues_session"):
                ok = bool(ai) == bool(human)
            else:
                ok = ai == human
            if ok:
                same += 1
            else:
                disagree.setdefault(field, []).append((row["id"], human, ai))
        lines.append(f"| {field} | {len(real_blind)} | {same / len(real_blind):.4f} |")
    lines += ["", "needs_memory and continues_session follow the user's deliberate policy: vague work prompts are marked true and standalone or general prompts are marked false. Disagreement on these two fields is expected and is not a data error.", "", "## Intent confusion matrix", "", "| human | AI answer | AI lookup | AI act | AI build |", "|---|---|---|---|---|"]
    intents = ["answer", "lookup", "act", "build"]
    matrix = {h: {a: 0 for a in intents} for h in intents}
    for row in real_blind:
        matrix[row["intent"]][row["ai_label"]["intent"]] += 1
    for human in intents:
        lines.append("| " + human + " | " + " | ".join(str(matrix[human][a]) for a in intents) + " |")
    lines += ["", "## Disagreeing ids", "", "| field | id | human | AI |", "|---|---|---|---|"]
    for field in fields:
        for row_id, human, ai in disagree.get(field, []):
            lines.append(f"| {field} | {row_id} | {human} | {ai} |")
    lines += ["", "## Medium effort rows", "", "The router schema allows none, low and high; medium is not allowed. These source rows were marked unsure in the derived data; me.json was not edited.", ""]
    for row in me_derived:
        if row["id"] in medium_ids:
            lines.append(f"- {row['id']}: {row['prompt']}")
    AGREEMENT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"eval_ids: {len(eval_rows)}")
    print(f"train rows before validation: {len(train_all)}")
    print(f"validation rows: {len(val_rows)}")
    print(f"train rows excluding validation: {len(train_rows)}")
    print(f"blind real-label rows: {len(real_blind)}")
    print(f"blind eval rows: {len(eval_blind)}")
    print(f"blind unsure rows kept train only: {sum(1 for r in real_blind if r.get('unsure'))}")
    print(f"blind skipped rows kept train only: {sum(1 for r in blind if r['intent'] == '?')}")
    print(f"medium effort rows marked unsure: {len(medium_ids)}")
    print("dropped synthetic/user ids by source:")
    for src, ids in sorted(dropped_by_source.items()):
        print(f"  {src}: {len(ids)} {', '.join(ids)}")
    print(f"exact duplicate prompts dropped from train: {len(duplicate_drops)} {', '.join(duplicate_drops)}")
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    print("top 10 similarity pairs:")
    for score, left, right, author in pairs[:10]:
        print(f"  {left} {right} {score:.4f} ({author})")
    print("duplicate prompt check across eval and train:", 0 if len(seen) == len(eval_rows) + len(train_all) else "FAIL")
    print_counts("eval", eval_rows, ["intent", "language", "slice", "author", "prompt_author"])
    print_counts("train", train_rows, ["intent", "language", "slice", "author"])
    print_counts("validation", val_rows, ["intent", "language", "slice", "author"])
    print("eval prompt author counts:", counts(eval_rows, ["prompt_author"])["prompt_author"])


if __name__ == "__main__":
    main()
