import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from chi2_svm import chi2_svm_oof_and_test
from config import FINAL_BASE_COLUMNS, INNER_SPLITS, SEED
from data_utils import clip_prob, fit_oof_and_full_test, score_binary
from model_specs import base_model_specs, final_meta_model, mlp_model


def build_base_probabilities(x, xt, y, folds):
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 1)
    mlp_inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 21)
    oof_probs = {}
    test_probs = {}
    score_rows = []

    for key, model in base_model_specs(inner_cv).items():
        oof, test_prob, score, fitted = fit_oof_and_full_test(key, model, x, xt, y, folds)
        oof_probs[key] = oof
        test_probs[key] = test_prob
        score_rows.append(
            {
                "key": key,
                "model": key,
                **score,
                "selected_params": json.dumps(getattr(fitted, "best_params_", None), default=str),
            }
        )

    oof, test_prob, score, chi2_params = chi2_svm_oof_and_test(x, xt, y, folds)
    oof_probs["chi2"] = oof
    test_probs["chi2"] = test_prob
    score_rows.append(
        {
            "key": "chi2",
            "model": "Chi2 SVM",
            **score,
            "selected_params": json.dumps(chi2_params, default=str),
        }
    )

    oof, test_prob, score, fitted_nn = fit_oof_and_full_test("Raw MLP", mlp_model(mlp_inner_cv), x, xt, y, folds)
    oof_probs["nn_raw_mlp"] = oof
    test_probs["nn_raw_mlp"] = test_prob
    score_rows.append(
        {
            "key": "nn_raw_mlp",
            "model": "Raw MLP",
            **score,
            "selected_params": json.dumps(getattr(fitted_nn, "best_params_", None), default=str),
        }
    )

    base_scores = pd.DataFrame(score_rows).sort_values(["accuracy", "logloss"], ascending=[False, True])
    return (
        pd.DataFrame({c: oof_probs[c] for c in FINAL_BASE_COLUMNS}),
        pd.DataFrame({c: test_probs[c] for c in FINAL_BASE_COLUMNS}),
        base_scores,
    )


def fit_final_stack(oof_df, test_df, x, xt, y, folds):
    x_meta = np.hstack([oof_df[FINAL_BASE_COLUMNS].to_numpy(), x])
    xt_meta = np.hstack([test_df[FINAL_BASE_COLUMNS].to_numpy(), xt])
    meta = final_meta_model()
    oof = np.zeros(len(y), dtype=float)

    for train_idx, valid_idx in folds:
        fold_meta = clone(meta)
        fold_meta.fit(x_meta[train_idx], y[train_idx])
        oof[valid_idx] = fold_meta.predict_proba(x_meta[valid_idx])[:, 1]

    final_meta = clone(meta)
    final_meta.fit(x_meta, y)
    test_prob = final_meta.predict_proba(xt_meta)[:, 1]
    return clip_prob(oof), clip_prob(test_prob), score_binary(y, oof)
