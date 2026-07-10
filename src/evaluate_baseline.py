from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "sample_ru.parquet"
TEST_PATH = ROOT / "data" / "banking77_test_ru.parquet"
OUT_DIR = ROOT / "reports" / "generated"
MODEL_DIR = ROOT / "models"
RESULTS_PATH = OUT_DIR / "baseline_results.json"
CV_PATH = OUT_DIR / "baseline_cv_results.csv"
REPORT_PATH = OUT_DIR / "baseline_classification_report.csv"
FIGURE_PATH = OUT_DIR / "baseline_comparison.png"
MODEL_PATH = MODEL_DIR / "tfidf_logreg_pipeline.joblib"
RUBERT_RESULTS_PATH = OUT_DIR / "rubert_results.json"
RANDOM_STATE = 42

RU_STOP_WORDS = (
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по "
    "только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если "
    "уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей "
    "может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз "
    "тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом "
    "один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец "
    "два об другой хоть после над больше тот через эти нас про всего них какая много "
    "разве три эту моя впрочем свою этой перед иногда лучше чуть том нельзя такой им "
    "более всегда конечно всю между это меня мой моя мне я"
).split()


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    token_pattern=r"(?u)\b[а-яёa-z0-9]{2,}\b",
                    stop_words=RU_STOP_WORDS,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "logreg",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
    }


def top_confusions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    label_names: pd.Series,
) -> list[dict[str, object]]:
    labels = label_names.index.to_list()
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    for true_index, true_label in enumerate(labels):
        for predicted_index, predicted_label in enumerate(labels):
            count = int(matrix[true_index, predicted_index])
            if true_index != predicted_index and count:
                rows.append(
                    {
                        "true": label_names[true_label],
                        "predicted": label_names[predicted_label],
                        "count": count,
                    }
                )
    return sorted(rows, key=lambda row: (-row["count"], row["true"]))[:15]


def plot_comparison(results: dict) -> None:
    baseline = results["metrics"]
    rubert = results["rubert_reference"]
    labels = ["Accuracy", "Precision macro", "Recall macro", "Macro-F1"]
    baseline_values = [
        baseline["accuracy"],
        baseline["precision_macro"],
        baseline["recall_macro"],
        baseline["f1_macro"],
    ]
    rubert_values = [
        rubert["accuracy"],
        rubert["precision_macro"],
        rubert["recall_macro"],
        rubert["f1_macro"],
    ]

    positions = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2))
    baseline_bars = ax.bar(
        positions - width / 2,
        baseline_values,
        width,
        label="TF-IDF + логистическая регрессия",
        color="#5477b8",
    )
    rubert_bars = ax.bar(
        positions + width / 2,
        rubert_values,
        width,
        label="RuBERT",
        color="#c95757",
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение моделей на общей тестовой выборке")
    ax.set_xticks(positions, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    ax.bar_label(baseline_bars, fmt="%.3f", padding=3)
    ax.bar_label(rubert_bars, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)
    label_names = (
        train[["label", "label_text"]]
        .drop_duplicates()
        .set_index("label")["label_text"]
        .sort_index()
    )

    search = GridSearchCV(
        build_pipeline(),
        {"logreg__C": [1, 3, 5, 10]},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    started = time.perf_counter()
    search.fit(train["text_ru"], train["label"])
    fit_seconds = time.perf_counter() - started

    model = search.best_estimator_
    predictions = model.predict(test["text_ru"])
    official_metrics = calculate_metrics(test["label"], predictions)

    test_seen_in_train = test["text_ru"].isin(set(train["text_ru"]))
    unseen_mask = ~test_seen_in_train
    unseen_metrics = calculate_metrics(
        test.loc[unseen_mask, "label"], predictions[unseen_mask]
    )

    cv_results = (
        pd.DataFrame(search.cv_results_)[
            [
                "param_logreg__C",
                "mean_test_score",
                "std_test_score",
                "rank_test_score",
            ]
        ]
        .rename(
            columns={
                "param_logreg__C": "C",
                "mean_test_score": "macro_f1_mean",
                "std_test_score": "macro_f1_std",
                "rank_test_score": "rank",
            }
        )
        .sort_values("rank")
        .reset_index(drop=True)
    )

    labels = label_names.index.to_list()
    class_report = classification_report(
        test["label"],
        predictions,
        labels=labels,
        target_names=label_names.to_list(),
        output_dict=True,
        zero_division=0,
    )
    class_report_df = pd.DataFrame(class_report).T.loc[label_names.to_list()]

    rubert_metrics = json.loads(
        RUBERT_RESULTS_PATH.read_text(encoding="utf-8")
    )["metrics"]
    results = {
        "method": {
            "features": "TF-IDF: word unigrams and bigrams",
            "min_df": 2,
            "sublinear_tf": True,
            "classifier": "LogisticRegression",
            "best_c": int(search.best_params_["logreg__C"]),
            "selection": "5-fold StratifiedKFold by macro-F1",
            "random_state": RANDOM_STATE,
        },
        "data": {
            "train_rows": len(train),
            "test_rows": len(test),
            "classes": int(train["label"].nunique()),
            "train_repeated_translations": int(train["text_ru"].duplicated().sum()),
            "test_repeated_translations": int(test["text_ru"].duplicated().sum()),
            "test_translations_seen_in_train": int(test_seen_in_train.sum()),
            "unseen_test_rows": int(unseen_mask.sum()),
        },
        "model": {
            "features": len(model.named_steps["tfidf"].vocabulary_),
            "fit_and_selection_seconds": fit_seconds,
        },
        "metrics": official_metrics,
        "unseen_translation_metrics": unseen_metrics,
        "cv_results": json.loads(cv_results.to_json(orient="records")),
        "top_confusions": top_confusions(
            test["label"], predictions, label_names
        ),
        "rubert_reference": rubert_metrics,
    }

    joblib.dump(model, MODEL_PATH)
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cv_results.to_csv(CV_PATH, index=False, encoding="utf-8-sig")
    class_report_df.to_csv(REPORT_PATH, encoding="utf-8-sig")
    plot_comparison(results)

    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2))
    print(RESULTS_PATH)
    print(MODEL_PATH)


if __name__ == "__main__":
    main()
