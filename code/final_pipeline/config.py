from pathlib import Path


SEED = 42
N_SPLITS = 10
INNER_SPLITS = 5
PROB_EPS = 1e-6

CHI2_GAMMAS = (1.5, 3.0, 5.0)
CHI2_CS = (1.0, 2.0, 3.0)

FINAL_BASE_COLUMNS = ["logreg", "lda", "enet", "rf", "gb", "chi2", "nn_raw_mlp"]
FINAL_META_C = 1.5
FINAL_META_L1_RATIO = 0.5


def project_root() -> Path:
    """Find the nearest folder containing train.csv and test.csv."""
    here = Path(__file__).resolve()
    candidates = [here.parent, *here.parents[:5], Path.cwd()]
    seen = set()
    for folder in candidates:
        if folder in seen:
            continue
        seen.add(folder)
        if (folder / "train.csv").exists() and (folder / "test.csv").exists():
            return folder
    return Path.cwd()
