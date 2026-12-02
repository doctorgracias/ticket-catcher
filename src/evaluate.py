"""Оценка сохранённых моделей на тестовой выборке и построение графиков.

Запуск из корня проекта:  python src/evaluate.py
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from baseline_models import compute_metrics
from data_preprocessing import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_dirs, load_processed
from model import load_nn_model, nn_predict_proba

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
}


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def plot_confusion(cm, classes, title, path):
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.9), max(5, len(classes) * 0.8)))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title + " (colour = row-normalised share, numbers = counts)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar_chart(df, columns, title, path):
    x = np.arange(len(df))
    width = 0.8 / len(columns)
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, col in enumerate(columns):
        bars = ax.bar(x + k * width, df[col], width, label=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                    f"{b.get_height():.3f}", ha="center", fontsize=7)
    ax.set_xticks(x + width * (len(columns) - 1) / 2)
    ax.set_xticklabels(df["model"])
    ax.set_ylim(0, 1.1)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ensure_dirs()
    tfidf, svd_feats, labels, le = load_processed()
    classes = list(le.classes_)
    y_test = labels["test"]

    models = {name: joblib.load(MODELS_DIR / f) for name, f in MODEL_FILES.items()}
    nn_model = load_nn_model()

    rows = []
    for name in ("Logistic Regression", "Random Forest", "Neural Network"):
        if name == "Neural Network":
            y_pred = nn_predict_proba(nn_model, svd_feats["test"]).argmax(axis=1)
        else:
            y_pred = models[name].predict(tfidf["test"])

        report_txt = classification_report(y_test, y_pred, target_names=classes, zero_division=0)
        print(f"\n===== {name} =====\n{report_txt}")
        (REPORTS_DIR / f"classification_report_{slug(name)}.txt").write_text(report_txt, encoding="utf-8")
        report_df = pd.DataFrame(classification_report(
            y_test, y_pred, target_names=classes, zero_division=0, output_dict=True)).T
        report_df.round(4).to_csv(REPORTS_DIR / f"classification_report_{slug(name)}.csv", encoding="utf-8")

        cm = confusion_matrix(y_test, y_pred, labels=range(len(classes)))
        plot_confusion(cm, classes, f"Confusion matrix: {name}",
                       FIGURES_DIR / f"confusion_matrix_{slug(name)}.png")
        rows.append({"model": name, **compute_metrics(y_test, y_pred)})

    metrics = pd.DataFrame(rows)
    metrics.round(4).to_csv(REPORTS_DIR / "test_metrics.csv", index=False, encoding="utf-8")
    bar_chart(metrics, ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"],
              "Model comparison on the test set", FIGURES_DIR / "model_comparison.png")
    bar_chart(metrics, ["f1_macro", "f1_weighted"],
              "F1-score comparison on the test set", FIGURES_DIR / "f1_comparison.png")

    print("\nTest metrics:\n" + metrics.round(4).to_string(index=False))
    print(f"\nFigures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
