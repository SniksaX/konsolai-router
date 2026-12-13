#!/usr/bin/env python3
"""Summarize a run directory with results_base.json and results_adapter.json."""
import argparse
import json
import random
import re
import sys
from pathlib import Path

LENIENT = re.compile(r"intent\W*:\s*\W*(answer|lookup|act|build)\b", re.IGNORECASE)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def lenient_intent(raw):
    match = LENIENT.search(raw or "")
    return match.group(1).lower() if match else None


def strict_intent(pred):
    return (pred.get("parsed") or {}).get("intent")


def accuracy(preds, fn):
    return sum(1 for p in preds if fn(p) == p["label"]["intent"]) / len(preds) if preds else 0.0


def bootstrap_ci(values, seed=42, n=1000):
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = rng.choices(values, k=len(values))
        means.append(sum(sample) / len(sample))
    means.sort()
    def pct(q):
        pos = (len(means) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(means) - 1)
        return means[lo] + (means[hi] - means[lo]) * (pos - lo)
    return [pct(0.025), pct(0.975)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = Path(args.run_dir)
    base = load(run / "results_base.json")
    adapter = load(run / "results_adapter.json")
    bp = {p["id"]: p for p in base.get("predictions", [])}
    ap_ = {p["id"]: p for p in adapter.get("predictions", [])}
    ids = sorted(set(bp) & set(ap_))
    if not ids:
        raise SystemExit("no shared prediction ids")
    n = len(ids)
    adapter_correct = sum(1 for i in ids if strict_intent(ap_[i]) == ap_[i]["label"]["intent"])
    base_lenient_correct = sum(1 for i in ids if lenient_intent(bp[i].get("raw")) == bp[i]["label"]["intent"])
    adapter_acc = adapter_correct / n
    base_lenient_acc = base_lenient_correct / n
    diffs = [
        (1.0 if strict_intent(ap_[i]) == ap_[i]["label"]["intent"] else 0.0)
        - (1.0 if lenient_intent(bp[i].get("raw")) == bp[i]["label"]["intent"] else 0.0)
        for i in ids
    ]
    diff = sum(diffs) / n
    diff_ci = bootstrap_ci(diffs)
    user_ids = [i for i in ids if ap_[i]["label"].get("prompt_author") == "user"]
    user_adapter = sum(1 for i in user_ids if strict_intent(ap_[i]) == ap_[i]["label"]["intent"]) / len(user_ids) if user_ids else 0.0
    user_base = sum(1 for i in user_ids if lenient_intent(bp[i].get("raw")) == bp[i]["label"]["intent"]) / len(user_ids) if user_ids else 0.0

    print(f"n: {n}")
    print(f"adapter intent accuracy: {adapter_acc:.4f}")
    print(f"adapter intent accuracy ci95: [{adapter.get('intent_accuracy_ci95', [0.0, 0.0])[0]:.4f}, {adapter.get('intent_accuracy_ci95', [0.0, 0.0])[1]:.4f}]")
    print(f"base lenient intent accuracy: {base_lenient_acc:.4f}")
    print(f"paired intent diff (adapter - base lenient): {diff:.4f}")
    print(f"paired intent diff ci95: [{diff_ci[0]:.4f}, {diff_ci[1]:.4f}]")
    print(f"user rows n: {len(user_ids)}")
    print(f"adapter user intent accuracy: {user_adapter:.4f}")
    print(f"base lenient user intent accuracy: {user_base:.4f}")
    print(f"adapter effort accuracy: {adapter.get('effort_accuracy', 0.0):.4f}")
    print(f"base effort accuracy: {base.get('effort_accuracy', 0.0):.4f}")
    print(f"adapter language accuracy: {adapter.get('language_accuracy', 0.0):.4f}")
    print(f"base language accuracy: {base.get('language_accuracy', 0.0):.4f}")
    print(f"adapter json validity: {adapter.get('json_validity_rate', 0.0):.4f}")
    print(f"base json validity: {base.get('json_validity_rate', 0.0):.4f}")


if __name__ == "__main__":
    main()
