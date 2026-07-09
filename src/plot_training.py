"""Графики обучения RuBERT из MLflow -> reports/training_curves.png (для отчёта)."""
import os

import mlflow
import matplotlib.pyplot as plt

mlflow.set_tracking_uri("sqlite:///" + os.path.abspath("mlflow.db").replace("\\", "/"))
c = mlflow.tracking.MlflowClient()
exp = c.get_experiment_by_name("banking-classification-RuBERT")
runs = c.search_runs([exp.experiment_id],
                     filter_string="attributes.status = 'FINISHED'",
                     order_by=["start_time DESC"], max_results=1)
run = runs[0]


def hist(key):
    h = sorted(c.get_metric_history(run.info.run_id, key), key=lambda x: x.step)
    return [p.step for p in h], [p.value for p in h]


os.makedirs("reports", exist_ok=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

s, tr = hist("loss"); ax1.plot(s, tr, label="train loss")
s, ev = hist("eval_loss"); ax1.plot(s, ev, label="eval loss")
ax1.set_xlabel("шаг"); ax1.set_ylabel("loss"); ax1.set_title("Кривые потерь"); ax1.legend(); ax1.grid(alpha=0.3)

s, f1 = hist("eval_f1_score"); ax2.plot(s, f1, color="green", label="eval macro-F1")
ax2.set_xlabel("шаг"); ax2.set_ylabel("macro-F1"); ax2.set_title("Качество на валидации"); ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("reports/training_curves.png", dpi=150)
print("saved reports/training_curves.png")
