"""Обучение и сравнение трёх моделей: Logistic Regression, Random Forest, Neural Network.

Запуск из корня проекта:  python src/baseline_models.py
Лучшая модель выбирается по macro F1 на ВАЛИДАЦИОННОЙ выборке.
Метрики на тесте считаются один раз для итогового сравнения.
"""
import json
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from data_preprocessing import MODELS_DIR, RANDOM_STATE, REPORTS_DIR, ensure_dirs, load_processed
from model import BEST_MODEL_PATH, load_nn_model, nn_predict_proba
from train import train_model


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def main():
    ensure_dirs()
    tfidf, svd_feats, labels, le = load_processed()
    n_classes = len(le.classes_)
    results = []

    # ---------- Logistic Regression (TF-IDF) ----------
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    lr.fit(tfidf["train"], labels["train"])
    train_time = time.perf_counter() - t0
    joblib.dump(lr, MODELS_DIR / "logistic_regression.joblib")
    results.append(("Logistic Regression", lr, tfidf, train_time))

    # ---------- Random Forest (TF-IDF) ----------
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1,
                                random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    rf.fit(tfidf["train"], labels["train"])
    train_time = time.perf_counter() - t0
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib", compress=3)
    results.append(("Random Forest", rf, tfidf, train_time))

    # ---------- Neural Network (TF-IDF -> SVD) ----------
    print("Training Neural Network...")
    train_time = train_model(svd_feats["train"], labels["train"],
                             svd_feats["val"], labels["val"], num_classes=n_classes, verbose=False)
    nn_model = load_nn_model()
    results.append(("Neural Network", nn_model, svd_feats, train_time))

    # ---------- Метрики ----------
    rows = []
    for name, mdl, feats, train_time in results:
        if name == "Neural Network":
            predict = lambda X, m=mdl: nn_predict_proba(m, X).argmax(axis=1)
        else:
            predict = mdl.predict

        val_metrics = compute_metrics(labels["val"], predict(feats["val"]))

        t0 = time.perf_counter()
        y_pred = predict(feats["test"])
        inference_time = time.perf_counter() - t0
        m = compute_metrics(labels["test"], y_pred)

        rows.append({
            "model": name, **m,
            "val_f1_macro": val_metrics["f1_macro"],
            "train_time_sec": train_time,
            "inference_time_sec": inference_time,
            "inference_ms_per_sample": inference_time / len(labels["test"]) * 1000,
        })
        print(f"{name}: test F1 macro = {m['f1_macro']:.4f}, accuracy = {m['accuracy']:.4f}")

    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8")

    best = comp.sort_values("val_f1_macro", ascending=False).iloc[0]
    info = {
        "best_model": best["model"],
        "selection_criterion": "macro F1 on validation set",
        "val_f1_macro": float(best["val_f1_macro"]),
        "classes": list(le.classes_),
    }
    BEST_MODEL_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("\n" + comp.round(4).to_string(index=False))
    print(f"\nBest model (by validation macro F1): {best['model']}")
    print(f"Saved: {REPORTS_DIR / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
