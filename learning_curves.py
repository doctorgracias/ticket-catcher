import sys
sys.path.insert(0, "src")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from data_preprocessing import FIGURES_DIR, RANDOM_STATE, load_processed

tfidf, _, labels, _ = load_processed()
X, y = tfidf["train"], labels["train"]   # только train, тест не используется
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, mdl) in zip(axes, models.items()):
    sizes, tr, va = learning_curve(mdl, X, y, cv=cv, scoring="f1_macro",
                                   train_sizes=np.linspace(0.2, 1.0, 5), random_state=RANDOM_STATE)
    ax.plot(sizes, tr.mean(axis=1), "o-", label="Train")
    ax.plot(sizes, va.mean(axis=1), "o-", label="Cross-validation")
    ax.set_title(name)
    ax.set_xlabel("Training set size")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Macro F1")
axes[0].legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "learning_curves_lr_rf.png", dpi=150)
print("Saved:", FIGURES_DIR / "learning_curves_lr_rf.png")