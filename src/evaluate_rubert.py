"""Recompute RuBERT test metrics and the confusion matrix from saved artifacts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "pt_save_pretrained"
TEST_PATH = ROOT / "data" / "banking77_test_ru.parquet"
OUT_DIR = ROOT / "reports" / "generated"
RESULTS_PATH = OUT_DIR / "rubert_results.json"
FIGURE_PATH = OUT_DIR / "confusion_matrix_test.png"


def evaluate(batch_size: int = 32) -> tuple[dict, np.ndarray, list[str]]:
    test = pd.read_parquet(TEST_PATH)
    texts = test["text_ru"].astype(str).tolist()
    labels = test["label"].astype(int).to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    predictions: list[int] = []
    weighted_losses: list[tuple[float, int]] = []
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        stop = start + batch_size
        batch = tokenizer(
            texts[start:stop],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        batch = {name: value.to(device) for name, value in batch.items()}
        batch_labels = torch.tensor(labels[start:stop], device=device)
        with torch.inference_mode():
            output = model(**batch, labels=batch_labels)
        predictions.extend(output.logits.argmax(dim=-1).cpu().tolist())
        weighted_losses.append((float(output.loss), len(batch_labels)))
    elapsed = time.perf_counter() - started

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    ordered_ids = sorted(np.unique(labels).tolist())
    matrix = confusion_matrix(labels, predictions, labels=ordered_ids)
    class_names = [model.config.id2label[class_id] for class_id in ordered_ids]

    confusions = []
    for true_index, true_name in enumerate(class_names):
        for predicted_index, predicted_name in enumerate(class_names):
            count = int(matrix[true_index, predicted_index])
            if true_index != predicted_index and count:
                confusions.append(
                    {"true": true_name, "predicted": predicted_name, "count": count}
                )
    confusions.sort(key=lambda item: (-item["count"], item["true"], item["predicted"]))

    results = {
        "source": {
            "model": str(MODEL_DIR.relative_to(ROOT)),
            "test_data": str(TEST_PATH.relative_to(ROOT)),
            "rows": len(labels),
            "device": str(device),
            "max_length": 64,
            "batch_size": batch_size,
        },
        "metrics": {
            "accuracy": float(accuracy_score(labels, predictions)),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "test_loss": sum(loss * size for loss, size in weighted_losses) / len(labels),
        },
        "timing_seconds": elapsed,
        "top_confusions": confusions[:20],
    }
    return results, matrix, class_names


def plot_matrix(matrix: np.ndarray, class_names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(15, 13))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax, fraction=0.026, pad=0.02, label="Число примеров")
    positions = np.arange(len(class_names))
    ax.set_xticks(positions, class_names, rotation=90, fontsize=5)
    ax.set_yticks(positions, class_names, fontsize=5)
    ax.set_xlabel("Предсказанный интент")
    ax.set_ylabel("Истинный интент")
    ax.set_title("Матрица ошибок RuBERT на тестовой выборке (3 076 обращений)")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, matrix, class_names = evaluate()
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_matrix(matrix, class_names)
    print(f"saved {RESULTS_PATH}")
    print(f"saved {FIGURE_PATH}")
    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
