# konsolai-router

Fine-tuning and evaluation lab for the intent router of [Konsolai](https://github.com/SniksaX/Konsolai), a Go terminal AI agent. The router reads each request and decides how Konsolai handles it: answer, inspect, act or build.

## Results

| Router | Intent accuracy | Valid JSON |
| --- | --- | --- |
| Keyword rules | 58.5% | 100% |
| Base model, untuned | 68.1% | 4.3% |
| **Konsolai router** | **81.9%** | **100%** |

- **56% fewer routing errors** than keyword rules
- **+13.8 points** over the untuned base model, confirmed by a significance gate set before the results
- **100% valid structured output**, with no constrained decoding

## How it was validated

Frozen test set, baselines measured first, pass/fail gate declared before the results. It passed.

## Stack

Ministral-3-3B-Instruct-2512 (Apache 2.0), LoRA with PEFT and TRL, trained on a single GPU.

Adapter: https://huggingface.co/Sniksax/konsolai-router-lora

## Layout

- `examples/lab/train_lora.py`: LoRA training
- `examples/lab/eval_local.py`, `eval_router.py`: evaluation and the significance gate
- `examples/lab/build_dataset.py`, `prepare_data.py`, `label_policy.py`: dataset build and label policy
- `examples/lab/summarize_run.py`, `log_run_mlflow.py`: run summary and MLflow logging
- `examples/lab/router_spec.md`: the router's output contract

Evaluation and training data are kept private so the test set stays clean.
