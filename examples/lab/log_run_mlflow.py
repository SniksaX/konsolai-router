#!/usr/bin/env python3
"""Log a router run directory to MLflow. Import mlflow only when configured."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from summarize_run import bootstrap_ci, lenient_intent, strict_intent


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise SystemExit("MLFLOW_TRACKING_URI is not set; refusing to guess a tracking server")
    run = Path(args.run_dir)
    base_path = run / "results_base.json"
    adapter_path = run / "results_adapter.json"
    base = load(base_path)
    adapter = load(adapter_path)
    import mlflow

    bp = {p["id"]: p for p in base.get("predictions", [])}
    ap_ = {p["id"]: p for p in adapter.get("predictions", [])}
    ids = sorted(set(bp) & set(ap_))
    if not ids:
        raise SystemExit("no shared prediction ids")
    adapter_correct = sum(1 for i in ids if strict_intent(ap_[i]) == ap_[i]["label"]["intent"]) / len(ids)
    base_correct = sum(1 for i in ids if lenient_intent(bp[i].get("raw")) == bp[i]["label"]["intent"]) / len(ids)
    diffs = [
        (1.0 if strict_intent(ap_[i]) == ap_[i]["label"]["intent"] else 0.0)
        - (1.0 if lenient_intent(bp[i].get("raw")) == bp[i]["label"]["intent"] else 0.0)
        for i in ids
    ]
    diff_ci = bootstrap_ci(diffs)
    user = [i for i in ids if ap_[i]["label"].get("prompt_author") == "user"]
    adapter_hash = ""
    adapter_file = run / "adapter_model.safetensors"
    if adapter_file.exists():
        h = hashlib.sha256()
        with open(adapter_file, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        adapter_hash = h.hexdigest()
    mlflow.set_experiment("konsolai-router")
    with mlflow.start_run():
        mlflow.log_params({"run_dir": str(run), "model": adapter.get("model", ""), "adapter_sha256": adapter_hash, "n": len(ids), "fields": ",".join(adapter.get("headline_fields", []))})
        mlflow.log_metrics({"adapter_intent_accuracy": adapter_correct, "base_lenient_intent_accuracy": base_correct, "paired_intent_diff": adapter_correct - base_correct, "paired_intent_diff_ci_low": diff_ci[0], "paired_intent_diff_ci_high": diff_ci[1], "user_rows_n": len(user), "adapter_effort_accuracy": adapter.get("effort_accuracy", 0.0), "base_effort_accuracy": base.get("effort_accuracy", 0.0), "adapter_language_accuracy": adapter.get("language_accuracy", 0.0), "base_language_accuracy": base.get("language_accuracy", 0.0), "adapter_json_validity": adapter.get("json_validity_rate", 0.0), "base_json_validity": base.get("json_validity_rate", 0.0)})
        mlflow.log_artifact(str(base_path))
        mlflow.log_artifact(str(adapter_path))


if __name__ == "__main__":
    main()
