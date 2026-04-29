from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

from src.bilstm_crf import BiLSTMCRFNER
from src.crf_baseline import CRFNER
from src.data_processing import (
    SentenceSample,
    combine_split_dicts,
    load_bigbio_splits,
    summarize_splits,
)
from src.metrics import compute_ner_metrics, tabular_rows
from src.rule_based import DictionaryNER
from src.utils import Timer, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Medical NER experiments: Rule-based vs CRF vs BiLSTM-CRF")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-docs-per-split", type=int, default=60)
    parser.add_argument("--max-tokens-per-sentence", type=int, default=80)
    parser.add_argument(
        "--run-bilstm",
        action="store_true",
        help="Run BiLSTM-CRF in addition to lightweight baselines.",
    )
    parser.add_argument("--skip-bilstm", action="store_true")
    parser.add_argument("--bilstm-epochs", type=int, default=3)
    parser.add_argument("--bilstm-batch-size", type=int, default=8)
    parser.add_argument("--bilstm-lr", type=float, default=1e-3)
    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/metrics/experiment_results.json",
    )
    return parser.parse_args()


def unpack_samples(samples: Sequence[SentenceSample]):
    tokens = [s.tokens for s in samples]
    tags = [s.tags for s in samples]
    return tokens, tags


def align_predictions(pred: Sequence[Sequence[str]], gold_tokens: Sequence[Sequence[str]]) -> List[List[str]]:
    aligned: List[List[str]] = []
    for p, tok in zip(pred, gold_tokens):
        p = list(p)
        if len(p) < len(tok):
            p = p + (["O"] * (len(tok) - len(p)))
        elif len(p) > len(tok):
            p = p[: len(tok)]
        aligned.append(p)
    return aligned


def evaluate_rule_based(x_train, y_train, x_test, y_test) -> Dict[str, float]:
    model = DictionaryNER()

    timer = Timer()
    timer.start()
    model.fit(x_train, y_train)
    train_seconds = timer.stop()

    timer.start()
    y_pred = model.predict_batch(x_test)
    infer_seconds = timer.stop()

    y_pred = align_predictions(y_pred, x_test)
    metrics = compute_ner_metrics(y_test, y_pred)
    metrics["train_seconds"] = train_seconds
    metrics["inference_seconds"] = infer_seconds
    return metrics


def evaluate_crf(x_train, y_train, x_test, y_test) -> Dict[str, float]:
    model = CRFNER(c1=0.1, c2=0.1, max_iterations=150)

    timer = Timer()
    timer.start()
    model.fit(x_train, y_train)
    train_seconds = timer.stop()

    timer.start()
    y_pred = model.predict_batch(x_test)
    infer_seconds = timer.stop()

    y_pred = align_predictions(y_pred, x_test)
    metrics = compute_ner_metrics(y_test, y_pred)
    metrics["train_seconds"] = train_seconds
    metrics["inference_seconds"] = infer_seconds
    return metrics


def evaluate_bilstm(
    x_train,
    y_train,
    x_test,
    y_test,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Dict[str, float]:
    model = BiLSTMCRFNER(epochs=epochs, batch_size=batch_size, lr=lr)

    timer = Timer()
    timer.start()
    model.fit(x_train, y_train)
    train_seconds = timer.stop()

    timer.start()
    y_pred = model.predict_batch(x_test)
    infer_seconds = timer.stop()

    y_pred = align_predictions(y_pred, x_test)
    metrics = compute_ner_metrics(y_test, y_pred)
    metrics["train_seconds"] = train_seconds
    metrics["inference_seconds"] = infer_seconds
    metrics["epoch_losses"] = model.history.epoch_losses
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    bc5cdr = load_bigbio_splits(
        dataset_id="bigbio/bc5cdr",
        config_name="bc5cdr_bigbio_kb",
        max_docs_per_split=args.max_docs_per_split,
        max_tokens=args.max_tokens_per_sentence,
    )
    ncbi = load_bigbio_splits(
        dataset_id="bigbio/ncbi_disease",
        config_name="ncbi_disease_bigbio_kb",
        max_docs_per_split=args.max_docs_per_split,
        max_tokens=args.max_tokens_per_sentence,
    )

    combined = combine_split_dicts([bc5cdr, ncbi])
    data_summary = summarize_splits(combined)

    train_samples = combined["train"]
    test_samples = combined["test"]

    x_train, y_train = unpack_samples(train_samples)
    x_test, y_test = unpack_samples(test_samples)

    results: Dict[str, Dict[str, float]] = {}

    print("Running rule-based baseline...")
    results["rule_based"] = evaluate_rule_based(x_train, y_train, x_test, y_test)

    print("Running CRF baseline...")
    results["crf"] = evaluate_crf(x_train, y_train, x_test, y_test)

    run_bilstm = args.run_bilstm and not args.skip_bilstm
    if run_bilstm:
        print("Running BiLSTM-CRF...")
        try:
            results["bilstm_crf"] = evaluate_bilstm(
                x_train,
                y_train,
                x_test,
                y_test,
                epochs=args.bilstm_epochs,
                batch_size=args.bilstm_batch_size,
                lr=args.bilstm_lr,
            )
        except Exception as exc:
            results["bilstm_crf"] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "token_accuracy": 0.0,
                "train_seconds": 0.0,
                "inference_seconds": 0.0,
                "error": str(exc),
            }
    else:
        print("Skipping BiLSTM-CRF (use --run-bilstm to enable deep model training).")

    out = {
        "args": vars(args),
        "data_summary": data_summary,
        "results": results,
        "rows": tabular_rows(results),
    }

    output_path = Path(args.output_json)
    save_json(out, output_path)

    print(f"Saved results to: {output_path}")
    for model_name, vals in results.items():
        print(
            f"{model_name:12s} | F1={vals.get('f1', 0.0):.4f} | "
            f"P={vals.get('precision', 0.0):.4f} | R={vals.get('recall', 0.0):.4f}"
        )


if __name__ == "__main__":
    main()
