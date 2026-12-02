"""Обучение нейронной сети (PyTorch) с Early Stopping по validation loss.

Запуск из корня проекта:  python src/train.py
Тестовая выборка здесь не используется.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_preprocessing import FIGURES_DIR, REPORTS_DIR, RANDOM_STATE, ensure_dirs, load_processed
from model import NN_META_PATH, NN_WEIGHTS_PATH, TicketClassifier

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 8
HIDDEN1, HIDDEN2, DROPOUT = 256, 128, 0.3


def set_seed(seed: int = RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(X_train, y_train, X_val, y_val, num_classes: int, verbose: bool = True):
    """Обучает сеть, сохраняет лучшие веса (по val loss) и метаданные. Возвращает время обучения."""
    set_seed()
    input_dim = X_train.shape[1]
    model = TicketClassifier(input_dim, num_classes, HIDDEN1, HIDDEN2, DROPOUT)

    # Веса классов против дисбаланса (считаются только по train)
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    g = torch.Generator().manual_seed(RANDOM_STATE)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train.astype(np.float32)), torch.from_numpy(y_train).long()),
        batch_size=BATCH_SIZE, shuffle=True, generator=g,
    )
    Xv = torch.from_numpy(X_val.astype(np.float32))
    yv = torch.from_numpy(y_val).long()

    best_val, best_epoch, wait = float("inf"), 0, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running, n = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
            n += len(xb)
        train_loss = running / n

        model.eval()
        with torch.no_grad():
            logits = model(Xv)
            val_loss = criterion(logits, yv).item()
            val_acc = (logits.argmax(1) == yv).float().mean().item()
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_accuracy": val_acc})
        if verbose:
            print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                  f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

        if val_loss < best_val - 1e-4:
            best_val, best_epoch, wait = val_loss, epoch, 0
            torch.save(model.state_dict(), NN_WEIGHTS_PATH)
        else:
            wait += 1
            if wait >= PATIENCE:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break
    train_time = time.perf_counter() - start

    meta = {
        "input_dim": int(input_dim), "num_classes": int(num_classes),
        "hidden1": HIDDEN1, "hidden2": HIDDEN2, "dropout": DROPOUT,
        "best_epoch": int(best_epoch), "best_val_loss": float(best_val),
        "epochs_run": len(history), "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
    }
    NN_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(REPORTS_DIR / "nn_training_history.csv", index=False)
    _plot_history(hist_df, best_epoch)
    return train_time


def _plot_history(hist: pd.DataFrame, best_epoch: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["epoch"], hist["train_loss"], label="Train loss")
    ax.plot(hist["epoch"], hist["val_loss"], label="Validation loss")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Neural network training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "nn_training_curve.png", dpi=150)
    plt.close(fig)


def main():
    ensure_dirs()
    _, svd_feats, labels, le = load_processed()
    train_time = train_model(svd_feats["train"], labels["train"],
                             svd_feats["val"], labels["val"], num_classes=len(le.classes_))
    print(f"\nTraining time: {train_time:.1f} s. Model saved to: {NN_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
