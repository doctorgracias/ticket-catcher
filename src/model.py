"""Нейронная сеть PyTorch и вспомогательные функции инференса."""
import json

import joblib
import numpy as np
import torch
import torch.nn as nn

from data_preprocessing import MODELS_DIR, PROCESSED_DIR, clean_text

NN_WEIGHTS_PATH = MODELS_DIR / "nn_model.pth"
NN_META_PATH = MODELS_DIR / "nn_metadata.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.json"


class TicketClassifier(nn.Module):
    """MLP: input -> Linear+ReLU+Dropout -> Linear+ReLU+Dropout -> Linear(num_classes)."""

    def __init__(self, input_dim: int, num_classes: int, hidden1: int = 256,
                 hidden2: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x):
        return self.net(x)  # логиты; softmax применяется в predict_proba / CrossEntropyLoss

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self(x), dim=1)


def load_nn_model():
    """Загрузка обученной нейросети по метаданным."""
    meta = json.loads(NN_META_PATH.read_text(encoding="utf-8"))
    model = TicketClassifier(meta["input_dim"], meta["num_classes"],
                             meta["hidden1"], meta["hidden2"], meta["dropout"])
    model.load_state_dict(torch.load(NN_WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    return model


def nn_predict_proba(model: TicketClassifier, features: np.ndarray, batch_size: int = 2048):
    """Вероятности нейросети для матрицы признаков (после SVD и стандартизации)."""
    out = []
    for i in range(0, len(features), batch_size):
        xb = torch.from_numpy(np.asarray(features[i:i + batch_size], dtype=np.float32))
        out.append(model.predict_proba(xb).numpy())
    return np.vstack(out)


def load_best_model_name() -> str:
    info = json.loads(BEST_MODEL_PATH.read_text(encoding="utf-8"))
    return info["best_model"]


def load_inference_bundle(model_name: str):
    """Все объекты, нужные для предсказания по сырому тексту."""
    bundle = {
        "name": model_name,
        "vectorizer": joblib.load(PROCESSED_DIR / "tfidf_vectorizer.joblib"),
        "label_encoder": joblib.load(PROCESSED_DIR / "label_encoder.joblib"),
    }
    if model_name == "Neural Network":
        bundle["svd"] = joblib.load(PROCESSED_DIR / "svd.joblib")
        bundle["scaler"] = joblib.load(PROCESSED_DIR / "svd_scaler.joblib")
        bundle["model"] = load_nn_model()
    elif model_name == "Logistic Regression":
        bundle["model"] = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    elif model_name == "Random Forest":
        bundle["model"] = joblib.load(MODELS_DIR / "random_forest.joblib")
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return bundle


def predict_proba_texts(bundle: dict, texts):
    """Вероятности по всем категориям для списка сырых текстов (n x n_classes)."""
    cleaned = [clean_text(t) for t in texts]
    X = bundle["vectorizer"].transform(cleaned)
    if bundle["name"] == "Neural Network":
        Z = bundle["scaler"].transform(bundle["svd"].transform(X))
        return nn_predict_proba(bundle["model"], Z)
    return bundle["model"].predict_proba(X)
