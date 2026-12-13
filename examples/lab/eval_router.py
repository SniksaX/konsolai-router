#!/usr/bin/env python3
"""Evaluate the router on the frozen lab/eval.jsonl.

Headline metrics are intent accuracy, intent macro F1, effort accuracy,
language accuracy and exact match on the trained fields. The majority and
keywords baselines never use eval labels for fitting or tuning.

The keywords baseline is deliberately tiny and documented here:
- lookup: starts with show, check, where, list, find, read, grep, inspect,
  tail, which, "what is using", or a phrase like "is <thing> running/up".
- answer: starts with what, why, how, explain, difference, when, who, can,
  does, do, is or are, unless the lookup rule matched first.
- build: starts with add, write, create, implement, refactor, rename, fix,
  update, make, extract, split, port, document, configure, support, handle,
  return, expose, wire or migrate.
- act: starts with restart, stop, start, kill, delete, remove, run, execute,
  apply, reload, enable, disable, install, pull, push, commit, revert,
  checkout, merge, rebase, tag, chmod, chown, truncate, rotate, prune, build,
  deploy, rollback, scale, backup, restore, open, close, flush, wipe, drop or
  vacuum.
- otherwise answer. Effort and language use the train majority.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_dataset import SYSTEM_PROMPT  # noqa: E402

DEFAULT_FIELDS = ["intent", "effort", "language"]
ROUTER_ORDER = ["intent", "language", "effort", "continues_session", "needs_memory"]
INFO_FIELDS = ["needs_memory", "continues_session", "reason", "reasoning", "task"]
LENIENT_INTENT = re.compile(r"intent\W*:\s*\W*(answer|lookup|act|build)\b", re.IGNORECASE)
SCHEMA = {"type": "object", "properties": {"intent": {"type": "string", "enum": ["answer", "lookup", "act", "build"]}, "language": {"type": "string"}, "reason": {"type": "string"}, "reasoning": {"type": "boolean"}, "effort": {"type": "string", "enum": ["none", "low", "high"]}, "task": {"type": "string", "enum": ["analysis", "docs", "other"]}, "continues_session": {"type": "integer"}, "needs_memory": {"type": "boolean"}}, "required": ["intent", "language", "reason", "reasoning", "effort", "task", "continues_session", "needs_memory"]}


def hid(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest(), 16)


def load_rows(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def v1_ids():
    path = ROOT / "eval_ids.txt"
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def prompt_author(row):
    return row.get("prompt_author") or ("user" if row.get("author") == "me" else "ai")


def parse_fields(raw):
    fields = [x.strip() for x in raw.split(",") if x.strip()]
    if not fields:
        raise SystemExit("--fields is empty")
    unknown = [x for x in fields if x not in ROUTER_ORDER]
    if unknown:
        raise SystemExit("unknown fields: " + ", ".join(unknown))
    return [x for x in ROUTER_ORDER if x in fields]


def pct(values, q):
    values = sorted(values)
    if not values:
        return 0.0
    pos = (len(values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def bootstrap_ci(values, seed=42, n=1000):
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = [sum(values[rng.randrange(len(values))] for _ in range(len(values))) / len(values) for _ in range(n)]
    return [pct(means, 0.025), pct(means, 0.975)]


def request_model(endpoint, model, api_key, prompt, max_tokens, timeout):
    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url += "/v1"
        url += "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + "\nThere is no previous conversation."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": {"name": "router_decision", "schema": SCHEMA}},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode()
    latency = (time.perf_counter() - started) * 1000
    return json.loads(body)["choices"][0]["message"]["content"], latency


def parse_json(content):
    try:
        obj = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def equal(field, left, right):
    if field in ("needs_memory", "continues_session"):
        return bool(left) == bool(right)
    return left == right


def macro_f1(rows, field="intent"):
    classes = ["answer", "lookup", "act", "build"]
    totals = []
    for cls in classes:
        tp = sum(1 for r in rows if r["label"].get(field) == cls and r["parsed"].get(field) == cls)
        fp = sum(1 for r in rows if r["label"].get(field) != cls and r["parsed"].get(field) == cls)
        fn = sum(1 for r in rows if r["label"].get(field) == cls and r["parsed"].get(field) != cls)
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        totals.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(totals) / len(totals) if totals else 0.0


def evaluate(rows, predictions, fields):
    valid = [p for p in predictions if p["parsed"] is not None]
    out = {"n": len(rows), "json_validity_rate": len(valid) / len(rows) if rows else 0.0, "json_valid_n": len(valid), "headline_fields": fields, "intent_accuracy": 0.0, "intent_macro_f1": 0.0, "effort_accuracy": 0.0, "language_accuracy": 0.0, "exact_match_rate": 0.0, "exact_match_n": len(valid), "exact_match_ci95": [0.0, 0.0], "intent_accuracy_ci95": [0.0, 0.0], "intent_confusion": {}, "by_slice": {}, "by_tag": {}, "by_author": {}, "v1_only": {"n": 0, "exact_match": 0.0}, "user_written": {"n": 0, "exact_match": 0.0}, "informational": {}, "latency_ms": {}}
    for p in valid:
        p["intent_ok"] = p["parsed"].get("intent") == p["label"].get("intent")
    intent_vals = [1.0 if p["intent_ok"] else 0.0 for p in valid]
    if valid:
        out["intent_accuracy"] = sum(intent_vals) / len(valid)
        out["intent_accuracy_ci95"] = bootstrap_ci(intent_vals)
        out["intent_macro_f1"] = macro_f1(valid)
        for field in ("effort", "language"):
            hits = sum(1 for p in valid if equal(field, p["parsed"].get(field), p["label"].get(field)))
            out[field + "_accuracy"] = hits / len(valid)
    exact = []
    for p in valid:
        p["exact"] = all(equal(field, p["parsed"].get(field), p["label"].get(field)) for field in fields)
        exact.append(1.0 if p["exact"] else 0.0)
    if exact:
        out["exact_match_rate"] = sum(exact) / len(exact)
        out["exact_match_ci95"] = bootstrap_ci(exact)
    v1_rows = [p for p in valid if p["label"].get("eval_v1")]
    user_rows = [p for p in valid if p["label"].get("prompt_author") == "user"]
    out["v1_only"] = {"n": len(v1_rows), "exact_match": sum(1.0 if p.get("exact") else 0.0 for p in v1_rows) / len(v1_rows) if v1_rows else 0.0}
    out["user_written"] = {"n": len(user_rows), "exact_match": sum(1.0 if p.get("exact") else 0.0 for p in user_rows) / len(user_rows) if user_rows else 0.0}
    for p in valid:
        actual, predicted = p["label"].get("intent", ""), p["parsed"].get("intent", "")
        out["intent_confusion"].setdefault(actual, {})
        out["intent_confusion"][actual][predicted] = out["intent_confusion"][actual].get(predicted, 0) + 1
    for key, target in (("slice", "by_slice"), ("prompt_author", "by_author")):
        buckets = {}
        for p in valid:
            value = p["label"].get(key, "")
            buckets.setdefault(value, []).append(1.0 if p.get("exact") else 0.0)
        out[target] = {k: {"n": len(v), "exact_match": sum(v) / len(v)} for k, v in sorted(buckets.items())}
    for tag in sorted({tag for p in valid for tag in p["label"].get("tags", [])}):
        vals = [1.0 if p.get("exact") else 0.0 for p in valid if tag in p["label"].get("tags", [])]
        out["by_tag"][tag] = {"n": len(vals), "exact_match": sum(vals) / len(vals)}
    for field in INFO_FIELDS:
        emitted = [p for p in valid if field in p["parsed"]]
        if emitted:
            hits = sum(1 for p in emitted if equal(field, p["parsed"][field], p["label"].get(field)))
            out["informational"][field] = {"n": len(emitted), "accuracy": hits / len(emitted)}
    latencies = [p["latency_ms"] for p in predictions if p["latency_ms"] is not None]
    out["latency_ms"] = {"n": len(latencies), "p50": pct(latencies, 0.5), "p95": pct(latencies, 0.95)}
    return out


def markdown(result, path):
    lines = ["# Router evaluation", "", f"n: {result['n']}", "", f"trained fields: {', '.join(result['headline_fields'])}", "", "## JSON validity", "", f"rate: {result['json_validity_rate']:.4f} ({result['json_valid_n']}/{result['n']})", "", "## Headline", "", "| metric | n | value |", "|---|---|---|", f"| intent accuracy | {result['exact_match_n']} | {result['intent_accuracy']:.4f} |", f"| intent macro F1 | {result['exact_match_n']} | {result['intent_macro_f1']:.4f} |", f"| effort accuracy | {result['exact_match_n']} | {result['effort_accuracy']:.4f} |", f"| language accuracy | {result['exact_match_n']} | {result['language_accuracy']:.4f} |", f"| exact match trained fields | {result['exact_match_n']} | {result['exact_match_rate']:.4f} |", "", f"Intent accuracy 95% CI: [{result['intent_accuracy_ci95'][0]:.4f}, {result['intent_accuracy_ci95'][1]:.4f}]", f"Exact match 95% CI: [{result['exact_match_ci95'][0]:.4f}, {result['exact_match_ci95'][1]:.4f}]", f"v1-only exact match: {result['v1_only']['exact_match']:.4f} (n={result['v1_only']['n']})", f"user-written exact match: {result['user_written']['exact_match']:.4f} (n={result['user_written']['n']})", "", "## Intent confusion", "", "| actual | predicted | n |", "|---|---|---|"]
    for actual, preds in result["intent_confusion"].items():
        for predicted, count in sorted(preds.items()):
            lines.append(f"| {actual} | {predicted} | {count} |")
    for title, key in (("By slice", "by_slice"), ("By tag", "by_tag"), ("By prompt author", "by_author")):
        lines += ["", f"## {title}", "", "| value | n | exact match |", "|---|---|---|"]
        for name, value in result[key].items():
            lines.append(f"| {name} | {value['n']} | {value['exact_match']:.4f} |")
    if result["informational"]:
        lines += ["", "## Informational fields (not headline)", "", "| field | n | accuracy |", "|---|---|---|"]
        for field, value in result["informational"].items():
            lines.append(f"| {field} | {value['n']} | {value['accuracy']:.4f} |")
    lines += ["", "## Latency", "", f"p50: {result['latency_ms']['p50']:.1f} ms, p95: {result['latency_ms']['p95']:.1f} ms (n={result['latency_ms']['n']})", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def train_majorities():
    rows = []
    with open(ROOT / "train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    unique = {}
    for row in rows:
        unique.setdefault(row["id"], row)
    intents = Counter(r["intent"] for r in unique.values())
    efforts = Counter(r["effort"] for r in unique.values())
    languages = Counter(r["language"] for r in unique.values())
    return intents.most_common(1)[0][0], efforts.most_common(1)[0][0], languages.most_common(1)[0][0]


def keyword_intent(prompt):
    text = prompt.strip().lower()
    if re.match(r"^(show|check|where|list|find|read|grep|inspect|tail|which|what is using)\b", text):
        return "lookup"
    if re.match(r"^is\b.*\b(running|up|healthy|open|listening)\b", text):
        return "lookup"
    if re.match(r"^(what|why|how|explain|difference|when|who|can|does|do|is|are)\b", text):
        return "answer"
    if re.match(r"^(add|write|create|implement|refactor|rename|fix|update|make|extract|split|port|document|configure|support|handle|return|expose|wire|migrate)\b", text):
        return "build"
    if re.match(r"^(restart|stop|start|kill|delete|remove|run|execute|apply|reload|enable|disable|install|pull|push|commit|revert|checkout|merge|rebase|tag|chmod|chown|truncate|rotate|prune|build|deploy|rollback|scale|backup|restore|open|close|flush|wipe|drop|vacuum)\b", text):
        return "act"
    return "answer"


def baseline_predictions(rows, kind, v1):
    maj_intent, maj_effort, maj_language = train_majorities()
    if kind == "majority":
        def predict(_prompt):
            return maj_intent
    else:
        predict = keyword_intent
    predictions = []
    for row in rows:
        parsed = {"intent": predict(row["prompt"]), "effort": maj_effort, "language": maj_language}
        label = {f: row[f] for f in ("intent", "effort", "language")}
        label["slice"] = row.get("slice", "")
        label["tags"] = row.get("tags", [])
        label["prompt_author"] = prompt_author(row)
        label["eval_v1"] = row["id"] in v1
        predictions.append({"id": row["id"], "prompt": row["prompt"], "parsed": parsed, "label": label, "latency_ms": None})
    return predictions


def compare(a_path, b_path, fields, gate=False):
    a = json.loads(Path(a_path).read_text(encoding="utf-8"))
    b = json.loads(Path(b_path).read_text(encoding="utf-8"))
    ap = {p["id"]: p for p in a.get("predictions", [])}
    bp = {p["id"]: p for p in b.get("predictions", [])}
    ids = sorted(set(ap) & set(bp))
    if not ids:
        print("compare: no shared ids")
        return

    def correct(p, field):
        return 1.0 if (p.get("parsed") or {}).get(field) == p.get("label", {}).get(field) else 0.0

    def lenient_intent(p):
        match = LENIENT_INTENT.search(p.get("raw") or "")
        return match.group(1).lower() if match else None

    def lenient_correct(p):
        return 1.0 if lenient_intent(p) == p.get("label", {}).get("intent") else 0.0

    intent = [correct(bp[i], "intent") - correct(ap[i], "intent") for i in ids]
    lenient = [lenient_correct(bp[i]) - lenient_correct(ap[i]) for i in ids]
    effort = [correct(bp[i], "effort") - correct(ap[i], "effort") for i in ids]
    exact = []
    for i in ids:
        left = all(correct(ap[i], f) == 1.0 for f in fields)
        right = all(correct(bp[i], f) == 1.0 for f in fields)
        exact.append((1.0 if right else 0.0) - (1.0 if left else 0.0))
    print(f"compare n={len(ids)}")
    print(f"intent_accuracy_delta={sum(intent) / len(intent):+.4f} ci95={bootstrap_ci(intent)}")
    print(f"intent_accuracy_delta_lenient={sum(lenient) / len(lenient):+.4f} ci95={bootstrap_ci(lenient)}")
    print(f"effort_accuracy_delta={sum(effort) / len(effort):+.4f} ci95={bootstrap_ci(effort)} (reported, never gated)")
    print(f"exact_match_delta={sum(exact) / len(exact):+.4f} ci95={bootstrap_ci(exact)}")
    print("note: strict intent accuracy counts invalid JSON as wrong")
    if gate:
        low = bootstrap_ci(intent)[0]
        print("gate: PASS" if low > 0 else "gate: FAIL")


def print_metrics(result):
    print(f"n: {result['n']}")
    print(f"json_validity_rate: {result['json_validity_rate']:.4f}")
    print(f"trained_fields: {','.join(result['headline_fields'])}")
    print(f"intent_accuracy: {result['intent_accuracy']:.4f} (n={result['exact_match_n']})")
    print(f"intent_macro_f1: {result['intent_macro_f1']:.4f} (n={result['exact_match_n']})")
    print(f"effort_accuracy: {result['effort_accuracy']:.4f} (n={result['exact_match_n']})")
    print(f"language_accuracy: {result['language_accuracy']:.4f} (n={result['exact_match_n']})")
    print(f"exact_match_trained_fields: {result['exact_match_rate']:.4f} (n={result['exact_match_n']})")
    print(f"intent_accuracy_ci95: {result['intent_accuracy_ci95']}")
    print(f"exact_match_ci95: {result['exact_match_ci95']}")
    print(f"v1_only_exact_match: {result['v1_only']['exact_match']:.4f} (n={result['v1_only']['n']})")
    print(f"user_written_exact_match: {result['user_written']['exact_match']:.4f} (n={result['user_written']['n']})")
    if result["informational"]:
        print("informational_fields:", json.dumps(result["informational"], sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("KONSOLAI_ROUTER_ENDPOINT", ""))
    ap.add_argument("--model", default=os.environ.get("KONSOLAI_ROUTER_MODEL", ""))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--summary", default="results.md")
    ap.add_argument("--fields", default="intent,effort,language")
    ap.add_argument("--eval", default="eval_v2.jsonl", help="eval JSONL, default lab/eval_v2.jsonl")
    ap.add_argument("--baseline", choices=["majority", "keywords"])
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--gate", action="store_true", help="compare only: PASS when the intent accuracy CI lower bound is above 0")
    args = ap.parse_args()
    fields = parse_fields(args.fields)
    if args.gate and not args.compare:
        ap.error("--gate requires --compare A B")
    if args.compare:
        compare(args.compare[0], args.compare[1], fields, args.gate)
        return
    eval_path = Path(args.eval)
    if not eval_path.is_absolute():
        eval_path = ROOT / eval_path
    rows = load_rows(eval_path)
    v1 = v1_ids()
    if args.baseline:
        predictions = baseline_predictions(rows, args.baseline, v1)
        result = evaluate(rows, predictions, fields)
        print("baseline:", args.baseline)
        print_metrics(result)
        return
    if not args.endpoint:
        ap.error("--endpoint is required unless --baseline is set")
    if not args.model:
        ap.error("--model is required unless --baseline is set")
    api_key = os.environ.get(args.api_key_env, "")
    predictions = []
    for row in rows:
        try:
            content, latency = request_model(args.endpoint, args.model, api_key, row["prompt"], args.max_tokens, args.timeout)
            parsed, raw = parse_json(content), content
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, ValueError) as exc:
            parsed, raw, latency = None, str(exc), None
        label = {k: row.get(k) for k in ROUTER_ORDER}
        label["slice"] = row.get("slice", "")
        label["tags"] = row.get("tags", [])
        label["prompt_author"] = prompt_author(row)
        label["eval_v1"] = row["id"] in v1
        predictions.append({"id": row["id"], "prompt": row["prompt"], "label": label, "raw": raw, "parsed": parsed, "latency_ms": latency})
    result = evaluate(rows, predictions, fields)
    result["predictions"] = predictions
    result["model"] = args.model
    result["endpoint"] = args.endpoint
    Path(args.results).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown(result, args.summary)
    print_metrics(result)


if __name__ == "__main__":
    main()
