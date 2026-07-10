from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "generated"
FIGURE_PATH = OUT_DIR / "training_curves.png"
RESULTS_PATH = OUT_DIR / "training_results.json"
EXPERIMENT_NAME = "banking-classification-RuBERT"


def metric_history(client, run_id: str, key: str) -> tuple[list[int], list[float]]:
    history = sorted(client.get_metric_history(run_id, key), key=lambda item: item.step)
    return [item.step for item in history], [item.value for item in history]


def main() -> None:
    tracking_path = str((ROOT / "mlflow.db").resolve()).replace("\\", "/")
    mlflow.set_tracking_uri(f"sqlite:///{tracking_path}")
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {EXPERIMENT_NAME}")

    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("Completed MLflow runs were not found")

    run = runs[0]
    train_steps, train_loss = metric_history(client, run.info.run_id, "loss")
    eval_steps, eval_loss = metric_history(client, run.info.run_id, "eval_loss")
    f1_steps, f1_values = metric_history(client, run.info.run_id, "eval_f1_score")
    if not f1_values:
        raise RuntimeError("Metric eval_f1_score is missing from the MLflow run")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(12, 4.5))

    loss_ax.plot(train_steps, train_loss, label="train loss")
    loss_ax.plot(eval_steps, eval_loss, label="eval loss")
    loss_ax.set(xlabel="шаг", ylabel="loss", title="Кривые потерь")
    loss_ax.legend()
    loss_ax.grid(alpha=0.3)

    f1_ax.plot(f1_steps, f1_values, color="green", label="eval macro-F1")
    f1_ax.set(xlabel="шаг", ylabel="macro-F1", title="Качество на валидации")
    f1_ax.legend()
    f1_ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)

    best_index = max(range(len(f1_values)), key=f1_values.__getitem__)
    results = {
        "source": "mlflow.db",
        "experiment": experiment.name,
        "run_id": run.info.run_id,
        "run_status": run.info.status,
        "history_points": {
            "loss": len(train_loss),
            "eval_loss": len(eval_loss),
            "eval_f1_score": len(f1_values),
        },
        "best_validation": {
            "step": f1_steps[best_index],
            "macro_f1": f1_values[best_index],
        },
    }
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(FIGURE_PATH.relative_to(ROOT))
    print(RESULTS_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
