import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import N_SPLITS, SEED, project_root
from data_utils import load_data
from stacking import build_base_probabilities, fit_final_stack


warnings.filterwarnings("ignore")


def save_final_prediction(root, test_prob, test_rows):
    pred = np.where(test_prob >= 0.5, 2, 1).astype(int)
    out_dir = root / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "final_prediction.txt", pred, fmt="%d")
    pd.DataFrame({"p_y2": test_prob, "prediction": pred}).to_csv(
        out_dir / "final_prediction_probabilities.csv",
        index=False,
    )
    if len(pred) != test_rows:
        raise AssertionError("Prediction length does not match test.csv.")
    if not set(np.unique(pred)).issubset({1, 2}):
        raise AssertionError("Predictions must contain only labels 1 and 2.")
    return pred


def main():
    root = project_root()
    train, test, feature_cols, x, xt, y_raw, y = load_data(root)
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(x, y))

    print(f"ROOT: {root}")
    print(f"Train shape: {train.shape}; test shape: {test.shape}; features: {len(feature_cols)}")
    print("Label counts:", pd.Series(y_raw).value_counts().sort_index().to_dict())

    oof_df, test_df, base_scores = build_base_probabilities(x, xt, y, folds)
    _, test_final, final_score = fit_final_stack(oof_df, test_df, x, xt, y, folds)
    pred = save_final_prediction(root, test_final, len(test))

    print("\nBase model OOF scores:")
    print(base_scores[["key", "accuracy", "logloss", "auc", "selected_params"]].round(6).to_string(index=False))
    print("\nFinal stack OOF score:", {k: round(v, 6) for k, v in final_score.items()})
    print(f"Rows: {len(pred)}; label 1: {int((pred == 1).sum())}; label 2: {int((pred == 2).sum())}")
    print(f"Saved: {root / 'submissions' / 'final_prediction.txt'}")


if __name__ == "__main__":
    main()
