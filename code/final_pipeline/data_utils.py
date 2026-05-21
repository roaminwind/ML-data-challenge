import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from config import PROB_EPS


def load_data(root: Path):
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    if "y" not in train.columns:
        raise ValueError("train.csv must contain a label column named 'y'.")

    feature_cols = list(test.columns)
    x = train[feature_cols].to_numpy(float)
    xt = test[feature_cols].to_numpy(float)
    y_raw = train["y"].astype(int).to_numpy()
    y = (y_raw == 2).astype(int)
    return train, test, feature_cols, x, xt, y_raw, y


def clip_prob(p):
    return np.clip(np.asarray(p, dtype=float), PROB_EPS, 1.0 - PROB_EPS)


def score_binary(y, p):
    p = clip_prob(p)
    return {
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)),
    }


def proba_positive(model, x):
    p = model.predict_proba(x)
    return p[:, 1] if p.ndim == 2 else p.ravel()


def fit_oof_and_full_test(name, model, x, xt, y, folds):
    """Fit one model per fold for OOF probabilities, then refit on all rows."""
    started = time.time()
    oof = np.zeros(len(y), dtype=float)

    for train_idx, valid_idx in folds:
        fold_model = clone(model)
        fold_model.fit(x[train_idx], y[train_idx])
        oof[valid_idx] = proba_positive(fold_model, x[valid_idx])

    full_model = clone(model)
    full_model.fit(x, y)
    test_prob = proba_positive(full_model, xt)
    score = score_binary(y, oof)
    print(
        f"{name:18s} acc={score['accuracy']:.6f} "
        f"logloss={score['logloss']:.6f} auc={score['auc']:.6f} "
        f"seconds={time.time() - started:.1f}",
        flush=True,
    )
    return clip_prob(oof), clip_prob(test_prob), score, full_model
