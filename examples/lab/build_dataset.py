#!/usr/bin/env python3
"""Build lab chat-format train and validation files from the frozen split."""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = """Classify the user's request into exactly one intent.
answer: greetings, questions, explanations, fixing or explaining a command, error or snippet the user pasted; anything answerable from general knowledge.
lookup: needs facts from this machine or project (files, versions, processes, ports) but changes nothing.
act: perform operations on the system (create, move or delete files and dirs, install, run commands, git).
build: write, modify or document code in a project (features, fixes, refactors, tests, docs, diagrams, exports).
If the user explicitly asks to search online, look something up on the web, or check a URL -> lookup.
References to the current location or its contents ('this', 'this one', 'here', 'this folder', 'the code here', 'ce dossier', 'ici', 'ce projet') mean the current directory -> lookup (or build if changes are requested). Never answer these without looking.
When unsure between answer and anything else, choose answer if the message is a question.
language is the ISO 639-1 code of the user's message.
reasoning=true when the request needs multi-step analysis: debugging an error or a pasted command, comparing approaches, non-trivial code questions. false for greetings, simple facts and simple commands.
effort is required: "none" | "low" | "high".
none: greetings, thanks, acknowledgements ('ok', 'good', 'merci', 'okey good'), small talk.
low: simple questions or single commands with an obvious answer. A single explicit command or a trivial operation is low. A how-to question about a well-known topic is low.
high: debugging, design or trade-off questions, analysis, multi-step tasks, anything with many constraints.
Acknowledgements and short reactions are ALWAYS intent answer, effort none, even after an act or build turn.
task is "analysis" when the user asks to analyse, review or give an opinion on code; "docs" when they ask to generate documentation, READMEs, diagrams or reports about code; otherwise "other".
continues_session: Pick the conversation this message follows up on, or 0 if it starts a new topic. Prefer 0 when unsure.
Prefer 0 (new topic) when the new request is a different task, even about the same project (e.g. a PDF overview after a README request).
needs_memory=true when the message refers to past conversations or decisions: last time, we decided, earlier, remember when, la dernière fois, on avait dit.
Never print a secret value in full. Refer to it by name and its first 4 characters."""


def hid(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest(), 16)


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


ROUTER_ORDER = ["intent", "language", "effort", "continues_session", "needs_memory"]
DEFAULT_FIELDS = ["intent", "effort", "language"]


def parse_fields(value):
    fields = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [f for f in fields if f not in ROUTER_ORDER]
    if unknown:
        raise SystemExit("unknown field(s): " + ", ".join(unknown))
    if not fields:
        raise SystemExit("--fields is empty")
    return [f for f in ROUTER_ORDER if f in fields]


def target(row, fields):
    return json.dumps({f: row[f] for f in fields}, ensure_ascii=False, separators=(",", ":"))


def chat(row, fields):
    payload = dict(row)
    payload["target"] = json.loads(target(row, fields))
    payload["messages"] = [
        {"role": "system", "content": SYSTEM_PROMPT + "\nThere is no previous conversation."},
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": target(row, fields)},
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def pct(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(values[lo])
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--repeat-me", type=int, default=3)
    ap.add_argument("--repeat-drafted", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fields", default="intent,effort,language", help="comma-separated target fields")
    args = ap.parse_args()
    fields = parse_fields(args.fields)

    rows = load_jsonl(ROOT / "train_rows.jsonl")
    eval_path = ROOT / ("eval_v2.jsonl" if (ROOT / "eval_v2.jsonl").exists() else "eval.jsonl")
    eval_rows = load_jsonl(eval_path)
    val = [r for r in rows if hid(r.get("group") or r["id"]) % 10 == 0]
    train_base = [r for r in rows if hid(r.get("group") or r["id"]) % 10 != 0]
    train = []
    for row in train_base:
        author = row.get("author", "")
        repeat = args.repeat_me if author == "me" else args.repeat_drafted if author == "llm_drafted" else 1
        for _ in range(max(1, repeat)):
            train.append(row)
    random.Random(args.seed).shuffle(train)
    with open(ROOT / "train.jsonl", "w", encoding="utf-8") as fh:
        for row in train:
            fh.write(chat(row, fields) + "\n")
    with open(ROOT / "val.jsonl", "w", encoding="utf-8") as fh:
        for row in val:
            fh.write(chat(row, fields) + "\n")

    line_lengths = []
    with open(ROOT / "train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                line_lengths.append(len(line.rstrip("\n")))
    prompt_lengths = [len(r["prompt"]) for r in train]
    stats = {
        "train_examples": len(train),
        "val_examples": len(val),
        "train_line_chars_min": min(line_lengths) if line_lengths else 0,
        "train_line_chars_median": pct(line_lengths, 0.5),
        "train_line_chars_p95": pct(line_lengths, 0.95),
        "train_line_chars_max": max(line_lengths) if line_lengths else 0,
        "prompt_chars_min": min(prompt_lengths) if prompt_lengths else 0,
        "prompt_chars_median": pct(prompt_lengths, 0.5),
        "prompt_chars_p95": pct(prompt_lengths, 0.95),
        "prompt_chars_max": max(prompt_lengths) if prompt_lengths else 0,
        "continues_session_train_rows": sum(1 for r in train if r.get("continues_session")),
        "continues_session_eval_rows": sum(1 for r in eval_rows if r.get("continues_session")),
    }
    stats["suggested_max_seq_len"] = min(2048, max(128, int(math.ceil((stats["train_line_chars_max"] / 4) / 64.0) * 64)))
    with open(ROOT / "data_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
        fh.write("\n")

    print(f"target_fields: {','.join(fields)}")
    print(f"train_examples: {stats['train_examples']}")
    print(f"val_examples: {stats['val_examples']}")
    print(f"train_line_chars min/median/p95/max: {stats['train_line_chars_min']:.0f}/{stats['train_line_chars_median']:.0f}/{stats['train_line_chars_p95']:.0f}/{stats['train_line_chars_max']}")
    print(f"prompt_chars min/median/p95/max: {stats['prompt_chars_min']:.0f}/{stats['prompt_chars_median']:.0f}/{stats['prompt_chars_p95']:.0f}/{stats['prompt_chars_max']}")
    print(f"suggested_max_seq_len: {stats['suggested_max_seq_len']}")
    print(f"continues_session true in train rows: {stats['continues_session_train_rows']}")
    print(f"continues_session true in eval rows: {stats['continues_session_eval_rows']}")
    print("train source counts:", dict(Counter(r.get("source") or r.get("author", "") for r in train)))
    print(f"router receives no previous turns; prev_turn is not in the input template")
    for i, row in enumerate(train[: max(0, args.show)]):
        print(f"--- example {i + 1} ---")
        print(json.dumps(json.loads(chat(row, fields)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
