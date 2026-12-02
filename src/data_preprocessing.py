"""Подготовка данных: загрузка, очистка, разбиение, TF-IDF, TruncatedSVD.

Запуск из корня проекта:  python src/data_preprocessing.py
"""
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ---------- Пути (относительно корня проекта) ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "support_tickets.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------- Параметры ----------
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
MIN_SAMPLES_PER_CLASS = 10   # классы реже порога нельзя корректно разбить стратифицированно
TFIDF_MAX_FEATURES = 10000
SVD_COMPONENTS = 300


def ensure_dirs():
    for d in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def clean_text(text) -> str:
    """Нижний регистр, удаление ссылок, e-mail, тегов и лишних символов."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<[^>]*>", " ", text)          # плейсхолдеры вида <name>
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_clean(path: Path = RAW_PATH) -> pd.DataFrame:
    """Загрузка датасета, фильтр English, очистка, удаление пропусков и дубликатов."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put support_tickets.csv into data/raw/."
        )
    df = pd.read_csv(path)
    required = {"subject", "body", "queue", "language"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {sorted(missing_cols)}")
    print(f"Loaded rows: {len(df)}")

    df = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()
    print(f"Rows with language == 'en': {len(df)}")

    # Нет целевой категории -> удаляем; пустые subject/body -> пустая строка
    df = df.dropna(subset=["queue"])
    df["queue"] = df["queue"].astype(str).str.strip()
    df = df[df["queue"] != ""]
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)

    df["text"] = (df["subject"] + " " + df["body"]).apply(clean_text)
    before = len(df)
    df = df[df["text"] != ""]
    print(f"Removed empty texts: {before - len(df)}")

    before = len(df)
    df = df.drop_duplicates(subset=["text", "queue"])
    print(f"Removed duplicates (same text and queue): {before - len(df)}")

    # Один текст с разными категориями -- противоречивая разметка, оставляем первую
    before = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first")
    print(f"Removed conflicting duplicates (same text, different queue): {before - len(df)}")

    counts = df["queue"].value_counts()
    rare = counts[counts < MIN_SAMPLES_PER_CLASS].index.tolist()
    if rare:
        print(f"Dropped rare classes (< {MIN_SAMPLES_PER_CLASS} samples): {rare}")
        df = df[~df["queue"].isin(rare)]

    return df[["text", "queue"]].reset_index(drop=True)


def analyze_distribution(df: pd.DataFrame):
    """Анализ распределения категорий: таблица CSV + график."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = df["queue"].value_counts()
    dist = pd.DataFrame({
        "queue": counts.index,
        "count": counts.values,
        "share_percent": (counts.values / counts.sum() * 100).round(2),
    })
    dist.to_csv(REPORTS_DIR / "category_distribution.csv", index=False, encoding="utf-8")
    print("\nCategory distribution:")
    print(dist.to_string(index=False))
    print(f"Imbalance ratio (max/min): {counts.max() / counts.min():.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(dist["queue"][::-1], dist["count"][::-1], color="#4C72B0")
    ax.set_xlabel("Number of tickets")
    ax.set_title("Category distribution (English tickets)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "category_distribution.png", dpi=150)
    plt.close(fig)


def split_data(df: pd.DataFrame):
    """Стратифицированное разбиение train / val / test (70 / 15 / 15)."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["queue"], random_state=RANDOM_STATE
    )
    val_rel = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_rel, stratify=train_val["queue"], random_state=RANDOM_STATE
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_features(train, val, test):
    """TF-IDF и TruncatedSVD обучаются ТОЛЬКО на train (без утечки данных)."""
    le = LabelEncoder()
    y_train = le.fit_transform(train["queue"])
    y_val = le.transform(val["queue"])
    y_test = le.transform(test["queue"])

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2), min_df=2,
        sublinear_tf=True, stop_words="english", dtype=np.float32,
    )
    X_train = vectorizer.fit_transform(train["text"])
    X_val = vectorizer.transform(val["text"])
    X_test = vectorizer.transform(test["text"])
    print(f"\nTF-IDF matrix (train): {X_train.shape}")

    n_comp = max(2, min(SVD_COMPONENTS, X_train.shape[1] - 1, X_train.shape[0] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    Z_train = svd.fit_transform(X_train)
    Z_val = svd.transform(X_val)
    Z_test = svd.transform(X_test)
    print(f"SVD components: {n_comp}, explained variance: {svd.explained_variance_ratio_.sum():.3f}")

    # Стандартизация SVD-признаков для стабильного обучения нейросети (fit только на train)
    scaler = StandardScaler()
    Z_train = scaler.fit_transform(Z_train)
    Z_val = scaler.transform(Z_val)
    Z_test = scaler.transform(Z_test)

    tfidf = {"train": X_train, "val": X_val, "test": X_test}
    svd_feats = {"train": Z_train, "val": Z_val, "test": Z_test}
    labels = {"train": y_train, "val": y_val, "test": y_test}
    return vectorizer, svd, scaler, le, tfidf, svd_feats, labels


def save_artifacts(train, val, test, vectorizer, svd, scaler, le, tfidf, svd_feats, labels):
    train.to_csv(PROCESSED_DIR / "train.csv", index=False, encoding="utf-8")
    val.to_csv(PROCESSED_DIR / "val.csv", index=False, encoding="utf-8")
    test.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8")
    for part in ("train", "val", "test"):
        sp.save_npz(PROCESSED_DIR / f"X_{part}_tfidf.npz", tfidf[part])
        np.save(PROCESSED_DIR / f"X_{part}_svd.npy", svd_feats[part].astype(np.float32))
        np.save(PROCESSED_DIR / f"y_{part}.npy", labels[part])
    joblib.dump(vectorizer, PROCESSED_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(svd, PROCESSED_DIR / "svd.joblib")
    joblib.dump(scaler, PROCESSED_DIR / "svd_scaler.joblib")
    joblib.dump(le, PROCESSED_DIR / "label_encoder.joblib")


def load_processed():
    """Загрузка подготовленных признаков и меток."""
    parts = ("train", "val", "test")
    tfidf = {p: sp.load_npz(PROCESSED_DIR / f"X_{p}_tfidf.npz") for p in parts}
    svd_feats = {p: np.load(PROCESSED_DIR / f"X_{p}_svd.npy") for p in parts}
    labels = {p: np.load(PROCESSED_DIR / f"y_{p}.npy") for p in parts}
    le = joblib.load(PROCESSED_DIR / "label_encoder.joblib")
    return tfidf, svd_feats, labels, le


def main():
    ensure_dirs()
    df = load_and_clean()
    print(f"Rows after cleaning: {len(df)}")
    analyze_distribution(df)
    train, val, test = split_data(df)
    print(f"\nSplit sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")
    feats = build_features(train, val, test)
    save_artifacts(train, val, test, *feats)
    print(f"\nProcessed data saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
