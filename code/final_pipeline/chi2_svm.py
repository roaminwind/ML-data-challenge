import numpy as np
from sklearn.metrics.pairwise import chi2_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from config import CHI2_CS, CHI2_GAMMAS, INNER_SPLITS, SEED
from data_utils import clip_prob, score_binary


def tune_chi2(x, y):
    """Select chi-square SVM parameters inside one training split."""
    inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 11)
    best = (-1.0, None, None)
    for gamma in CHI2_GAMMAS:
        kernel = chi2_kernel(x, x, gamma=gamma)
        for c_value in CHI2_CS:
            pred = np.zeros(len(y), dtype=int)
            for train_pos, valid_pos in inner.split(x, y):
                clf = SVC(C=c_value, kernel="precomputed", probability=False)
                clf.fit(kernel[np.ix_(train_pos, train_pos)], y[train_pos])
                pred[valid_pos] = clf.predict(kernel[np.ix_(valid_pos, train_pos)])
            acc = (pred == y).mean()
            if acc > best[0]:
                best = (acc, gamma, c_value)
    return best[1], best[2]


def chi2_svm_oof_and_test(x, xt, y, folds):
    """OOF/test probabilities with fold-wise chi-square SVM tuning."""
    oof = np.zeros(len(y), dtype=float)
    for train_idx, valid_idx in folds:
        gamma, c_value = tune_chi2(x[train_idx], y[train_idx])
        k_train = chi2_kernel(x[train_idx], x[train_idx], gamma=gamma)
        k_valid = chi2_kernel(x[valid_idx], x[train_idx], gamma=gamma)
        clf = SVC(C=c_value, kernel="precomputed", probability=True)
        clf.fit(k_train, y[train_idx])
        oof[valid_idx] = clf.predict_proba(k_valid)[:, 1]

    gamma, c_value = tune_chi2(x, y)
    final = SVC(C=c_value, kernel="precomputed", probability=True)
    final.fit(chi2_kernel(x, x, gamma=gamma), y)
    test_prob = final.predict_proba(chi2_kernel(xt, x, gamma=gamma))[:, 1]
    score = score_binary(y, oof)
    report_gamma = 2.0 * gamma
    return clip_prob(oof), clip_prob(test_prob), score, {"gamma": report_gamma, "C": c_value}
