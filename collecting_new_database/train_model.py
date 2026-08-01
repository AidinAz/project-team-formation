

import os
import sys
import json
import pickle
import hashlib
import argparse
import warnings
import itertools
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.ensemble          import RandomForestClassifier, ExtraTreesClassifier
from sklearn.multiclass        import OneVsRestClassifier
from sklearn.calibration       import CalibratedClassifierCV
from sklearn.model_selection   import StratifiedKFold, GroupKFold
from sklearn.metrics           import (
    f1_score, precision_score, recall_score, hamming_loss,
    average_precision_score,
)

from classifier import MultiLabelEnsemble

# ── Config ────────────────────────────────────────────────────────────────────

ROLES      = ["Backend", "Frontend", "Mobile", "DevOps", "DataScientist"]
SEED       = 42
N_FOLDS    = 5

# Bookkeeping columns (present in the merged CSV, never used as features).
ID_COL      = "login"             # developer id — groups the CV split
GT_FLAG_COL = "is_ground_truth"   # 1 = Stack-Overflow row, oversampled in-fold


GT_OVERSAMPLE = 2

MIN_SUPPORT      = 10     # min rows a feature must appear in to be kept
CORR_THRESHOLD   = 0.85   # Spearman correlation threshold for feature dropping
IMPORTANCE_FLOOR = 1e-5   # features below this mean importance get pruned
SMOTE_MIN_RATIO  = 0.5    # apply SMOTE if minority < 50% of majority
N_ESTIMATORS     = 700    # number of trees

BACKEND_TARGET_PREVALENCE = 0.40   # target fraction of rows with Backend=1

# Per-role probability threshold floors
THRESHOLD_FLOORS = {
    "Backend":       0.25,
    "Frontend":      0.25,
    "Mobile":        0.20,
    "DevOps":        0.20,
    "DataScientist": 0.20,
}

DEFAULT_ALGO = "rf"   # rf | extra_trees | lgbm | xgboost


TUNE_FRAC  = 0.20  
TUNE_FOLDS = 3 

DEFAULT_PARAM_GRIDS = {
    "rf": {
        "n_estimators":     [400, 700],
        "min_samples_leaf": [1, 2, 4],
        "max_features":     ["sqrt", 0.3, 0.5],
    },
    "extra_trees": {
        "n_estimators":     [400, 700],
        "min_samples_leaf": [1, 2, 4],
        "max_features":     ["sqrt", 0.3, 0.5],
    },
    "lgbm": {
        "n_estimators":      [400, 700],
        "num_leaves":        [31, 63],
        "learning_rate":     [0.03, 0.05, 0.1],
        "min_child_samples": [10, 20],
    },
    "xgboost": {
        "n_estimators":     [400, 700],
        "max_depth":        [4, 6, 8],
        "learning_rate":    [0.03, 0.05, 0.1],
        "min_child_weight": [1, 5],
    },
}


# ── Estimator factory ─────────────────────────────────────────────────────────

def build_estimator(algo: str, seed: int, n_estimators: int) -> object:

    if algo == "rf":
        return RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    if algo == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    if algo == "lgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError:
            sys.exit(
                "\n[ERROR] lightgbm not installed.\n"
                "  Install: pip install lightgbm\n"
            )
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=-1,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=0.1,
            is_unbalance=True,      # handles class imbalance natively
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    if algo == "xgboost":
        try:
            import xgboost as xgb
        except ImportError:
            sys.exit(
                "\n[ERROR] xgboost not installed.\n"
                "  Install: pip install xgboost\n"
            )
        return xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
            # scale_pos_weight is set per-role in the training loop
        )

    sys.exit(
        f"\n[ERROR] Unknown --algo '{algo}'.\n"
        "  Choose: rf | extra_trees | lgbm | xgboost\n"
    )


# ── Multi-label stratified split ──────────────────────────────────────────────

def multilabel_stratified_splits(Y: np.ndarray, n_splits: int, seed: int):

    strata = np.array([
        hashlib.md5(row.tobytes()).hexdigest()[:8]
        for row in Y
    ])

    # Check if stratification is feasible
    counts = pd.Series(strata).value_counts()
    if counts.min() < n_splits:
        # Fall back to stratifying on the most imbalanced role
        most_imbalanced = np.argmin(Y.sum(axis=0))
        strata = Y[:, most_imbalanced]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(Y)), strata))


def grouped_splits(login: np.ndarray, n_splits: int):

    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(np.zeros(len(login)), groups=login))


# ── Held-out tuning split (grouped by login) ──────────────────────────────────

def carve_tuning_split(login: np.ndarray, tune_frac: float, seed: int) -> np.ndarray:

    groups = np.unique(login)
    rng    = np.random.RandomState(seed)
    perm   = rng.permutation(len(groups))
    n_tune = max(1, int(round(len(groups) * tune_frac)))
    tune_groups = set(groups[perm[:n_tune]].tolist())
    is_tune = np.array([g in tune_groups for g in login], dtype=bool)
    return is_tune


def _macro_pr_auc(Y_true: np.ndarray, probs: np.ndarray) -> float:
    """Macro-averaged PR-AUC (average precision) over roles; skips empty roles."""
    scores = []
    for i in range(Y_true.shape[1]):
        y = Y_true[:, i]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        scores.append(average_precision_score(y, probs[:, i]))
    return float(np.mean(scores)) if scores else 0.0


def tune_hyperparameters(
    X_tune: np.ndarray,
    Y_tune: np.ndarray,
    login_tune: np.ndarray,
    algo: str,
    param_grid: dict,
    n_folds: int = TUNE_FOLDS,
    seed: int = SEED,
) -> tuple[dict, list]:

    keys    = list(param_grid.keys())
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*param_grid.values())]
    splits  = grouped_splits(login_tune, n_folds)

    n_dev = len(np.unique(login_tune))
    print(f"\nHyperparameter tuning on held-out split  [algo={algo}]")
    print(f"  Tuning rows: {len(X_tune)}  |  developers: {n_dev}  |  "
          f"configs: {len(configs)}  |  inner folds: {n_folds}")
    print(f"  Selection metric: macro PR-AUC (threshold-free)\n")

    results = []
    for c, params in enumerate(configs, 1):
        fold_scores = []
        for train_idx, val_idx in splits:
            X_tr, Y_tr = X_tune[train_idx], Y_tune[train_idx]
            X_va, Y_va = X_tune[val_idx],   Y_tune[val_idx]
            va_probs = np.zeros((len(val_idx), len(ROLES)))
            for i, role in enumerate(ROLES):
                base = build_estimator(algo, seed, params.get("n_estimators", N_ESTIMATORS))
                base.set_params(**params)
                if algo == "xgboost":
                    y_r = Y_tr[:, i]; n_pos = int(y_r.sum()); n_neg = len(y_r) - n_pos
                    base.set_params(scale_pos_weight=max(n_neg / max(n_pos, 1), 1.0))
                cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
                cal.fit(X_tr, Y_tr[:, i])
                va_probs[:, i] = cal.predict_proba(X_va)[:, 1]
            fold_scores.append(_macro_pr_auc(Y_va, va_probs))
        mean_s = float(np.mean(fold_scores))
        std_s  = float(np.std(fold_scores))
        results.append({"params": params, "mean_pr_auc": mean_s, "std_pr_auc": std_s})
        print(f"  [{c:>2}/{len(configs)}] PR-AUC={mean_s:.4f} ±{std_s:.4f}  {params}")

    results.sort(key=lambda r: r["mean_pr_auc"], reverse=True)
    best = results[0]
    print(f"\n  Best config: PR-AUC={best['mean_pr_auc']:.4f} ±{best['std_pr_auc']:.4f}")
    print(f"  Frozen params: {best['params']}")
    return best["params"], results


def rebalance_backend(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    login: np.ndarray,
    is_gt: np.ndarray,
    target: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:

    current = Y["Backend"].mean()
    if current <= target:
        print(f"\nBackend rebalancing: already at {current:.1%}, target {target:.0%} — skipping")
        return X, Y, login, is_gt

    # Identify pure Backend-only rows
    other_roles = [r for r in ROLES if r != "Backend"]
    pure_backend_mask = (Y["Backend"] == 1) & (Y[other_roles].sum(axis=1) == 0)
    pure_backend_idx  = Y[pure_backend_mask].index.tolist()


    n_total  = len(Y)
    n_pure   = len(pure_backend_idx)
    n_multi  = int(Y["Backend"].sum()) - n_pure

    n_drop_needed = int((n_multi + n_pure - target * n_total) / (1 - target))

    if n_drop_needed > n_pure:
        # Can't reach target with pure-only drops; drop all pure rows instead
        # and report the best-effort achieved prevalence.
        n_drop = n_pure
        best_effort = n_multi / (n_total - n_pure)
        print(f"\n[warn] Target {target:.0%} unreachable by pure-Backend-only removal "
              f"(would need {n_drop_needed} drops, only {n_pure} pure rows exist).")
        print(f"       Dropping all {n_pure} pure rows → best-effort {best_effort:.1%}")
    else:
        n_drop = max(0, n_drop_needed)

    if n_drop == 0:
        print(f"\nBackend rebalancing: nothing to drop")
        return X, Y, login, is_gt

    rng = np.random.default_rng(SEED)
    drop_idx = rng.choice(pure_backend_idx, size=n_drop, replace=False).tolist()
    keep_idx  = [i for i in X.index if i not in set(drop_idx)]

    X_out = X.loc[keep_idx].reset_index(drop=True)
    Y_out = Y.loc[keep_idx].reset_index(drop=True)
    # keep_idx are RangeIndex labels == positions, so they index the arrays too
    login_out = login[keep_idx]
    is_gt_out = is_gt[keep_idx]

    new_prev = Y_out["Backend"].mean()
    print(f"\nBackend rebalancing:")
    print(f"  Dropped {n_drop} pure-Backend-only rows")
    print(f"  Backend prevalence: {current:.1%} → {new_prev:.1%}  (target: {target:.0%})")
    print(f"  Remaining rows: {len(X_out)}")
    return X_out, Y_out, login_out, is_gt_out


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(path: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    print(f"Loading {path} …")
    df = pd.read_csv(path, sep=";", low_memory=False)
    print(f"  Shape: {df.shape}")

    missing = [r for r in ROLES if r not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Missing label columns: {missing}")

    Y = df[ROLES].copy().astype(int)

    # ── Pull the bookkeeping columns out of the feature matrix ────────────
    # They travel alongside X (like Y) but must never be seen as features.
    if ID_COL in df.columns:
        login = df[ID_COL].astype(str).to_numpy()
    else:
        # Backward-compat: an older CSV without login — one group per row.
        print(f"  [warn] no '{ID_COL}' column — treating every row as its own group")
        login = np.array([f"row_{i:06d}" for i in range(len(df))])

    if GT_FLAG_COL in df.columns:
        is_gt = pd.to_numeric(df[GT_FLAG_COL], errors="coerce").fillna(0).astype(int).to_numpy()
    else:
        print(f"  [warn] no '{GT_FLAG_COL}' column — no rows will be oversampled in-fold")
        is_gt = np.zeros(len(df), dtype=int)

    drop_cols = ROLES + [c for c in (ID_COL, GT_FLAG_COL) if c in df.columns]
    X = df.drop(columns=drop_cols).copy()
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    print(f"  Features: {X.shape[1]}  |  Rows: {X.shape[0]}")
    print(f"  Unique developers (login): {len(np.unique(login))}")
    print(f"  Ground-truth rows (is_ground_truth=1): {int(is_gt.sum())}")
    print(f"\n  Label distribution:")
    for role in ROLES:
        count = Y[role].sum()
        pct   = count / len(Y) * 100
        print(f"    {role:<16} {count:>5} ({pct:.1f}%)")

    return X, Y, login, is_gt


# ── Feature selection: min support ───────────────────────────────────────────

def filter_min_support(X: pd.DataFrame, min_support: int) -> pd.DataFrame:
    support = (X != 0).sum(axis=0)
    keep    = support[support >= min_support].index.tolist()
    dropped = X.shape[1] - len(keep)
    print(f"\nMin-support filter (>={min_support} rows):")
    print(f"  Kept: {len(keep)}  |  Dropped: {dropped}")
    return X[keep]


# ── Feature selection: correlation filter ─────────────────────────────────────

def filter_correlated(X: pd.DataFrame, threshold: float) -> pd.DataFrame:

    print(f"\nCorrelation filter (Spearman > {threshold}):")

    # Compute on a sample for speed if dataset is large
    sample = X if len(X) <= 3000 else X.sample(3000, random_state=SEED)

    corr   = sample.corr(method="spearman").abs()
    upper  = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = set()

    for col in upper.columns:
        correlated_with = upper[col][upper[col] > threshold].index.tolist()
        for other in correlated_with:
            # Drop the one with lower variance (less informative)
            if X[col].var() >= X[other].var():
                to_drop.add(other)
            else:
                to_drop.add(col)

    keep   = [c for c in X.columns if c not in to_drop]
    print(f"  Kept: {len(keep)}  |  Dropped: {len(to_drop)}")
    return X[keep]


# ── SMOTE with label inheritance ──────────────────────────────────────────────

def apply_smote(X: pd.DataFrame, Y: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:

    try:
        from imblearn.over_sampling import SMOTE
        from sklearn.neighbors      import NearestNeighbors
    except ImportError:
        print("\n[warn] imbalanced-learn not installed — skipping SMOTE.")
        print("  Install: pip install imbalanced-learn")
        return X.values, Y.values

    X_arr = X.values.astype(float)
    Y_arr = Y.values.copy().astype(int)
    X_orig = X_arr.copy()

    print("\nSMOTE (with label inheritance):")

    for i, role in enumerate(ROLES):
        y_role     = Y_arr[:len(X_orig), i]  # only real rows
        n_pos      = int(y_role.sum())
        n_neg      = len(y_role) - n_pos
        ratio      = n_pos / max(n_neg, 1)

        if ratio >= SMOTE_MIN_RATIO:
            print(f"  {role:<16} ratio={ratio:.2f} — skipping")
            continue
        if n_pos < 6:
            print(f"  {role:<16} too few positives ({n_pos}) — skipping")
            continue

        print(f"  {role:<16} ratio={ratio:.2f} — applying SMOTE …")
        try:
            k         = min(5, n_pos - 1)
            sm        = SMOTE(random_state=SEED, k_neighbors=k)
            X_res, _  = sm.fit_resample(X_orig, y_role)
            n_syn     = len(X_res) - len(X_orig)
            X_syn     = X_res[len(X_orig):]

            # Inherit other role labels from nearest neighbours in original data
            nbrs      = NearestNeighbors(n_neighbors=1).fit(X_orig)
            _, idxs   = nbrs.kneighbors(X_syn)
            Y_syn     = Y_arr[:len(X_orig)][idxs[:, 0]].copy()
            Y_syn[:, i] = 1   # ensure the target role is set

            X_arr = np.vstack([X_arr, X_syn])
            Y_arr = np.vstack([Y_arr, Y_syn])
            print(f"    Added {n_syn} synthetic rows → total {len(X_arr)}")

        except Exception as e:
            print(f"    [warn] SMOTE failed for {role}: {e}")

    return X_arr, Y_arr


# ── Single CV loop: calibration + evaluation ──────────────────────────────────

def cv_evaluate_and_calibrate(
    X_real: np.ndarray,
    Y_real: np.ndarray,
    X_aug:  np.ndarray,
    Y_aug:  np.ndarray,
    login:  np.ndarray,
    is_gt:  np.ndarray,
    feat_cols: list,
    n_estimators: int,
    algo: str = "rf",
    gt_oversample: int = GT_OVERSAMPLE,
    params: dict = None,
) -> tuple[dict, np.ndarray]:

    print(f"\nCV loop ({N_FOLDS} folds, grouped by {ID_COL}) — calibration + evaluation  [algo={algo}] …")

    splits    = grouped_splits(login, N_FOLDS)
    oof_probs = np.zeros_like(Y_real, dtype=float)

    # Map real indices to augmented set for training
    n_real   = len(X_real)
    n_extra  = max(gt_oversample - 1, 0)   # extra copies of each SO train row

    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        print(f"  Fold {fold}/{N_FOLDS} …", flush=True)

        # Build augmented training set: real train rows + all synthetic rows
        X_tr_real = X_real[train_idx]
        Y_tr_real = Y_real[train_idx]
        X_syn     = X_aug[n_real:]
        Y_syn     = Y_aug[n_real:]

        # Duplicate only the SO-flagged rows that fell in *this* train_idx,
        # exactly mirroring how X_syn is appended above.
        gt_tr_mask = is_gt[train_idx].astype(bool)
        X_gt = np.vstack([X_tr_real[gt_tr_mask]] * n_extra) if (n_extra and gt_tr_mask.any()) else X_tr_real[:0]
        Y_gt = np.vstack([Y_tr_real[gt_tr_mask]] * n_extra) if (n_extra and gt_tr_mask.any()) else Y_tr_real[:0]

        X_parts = [X_tr_real] + ([X_syn] if len(X_syn) else []) + ([X_gt] if len(X_gt) else [])
        Y_parts = [Y_tr_real] + ([Y_syn] if len(Y_syn) else []) + ([Y_gt] if len(Y_gt) else [])
        X_tr = np.vstack(X_parts)
        Y_tr = np.vstack(Y_parts)

        X_val = X_real[val_idx]
        Y_val = Y_real[val_idx]

        # Build per-role calibrated classifiers
        fold_probs = np.zeros((len(val_idx), len(ROLES)))

        for i, role in enumerate(ROLES):
            base_clf = build_estimator(algo, SEED, n_estimators)
            if params:
                base_clf.set_params(**params)   # frozen tuned config
            # XGBoost: set scale_pos_weight per role (replaces class_weight="balanced")
            if algo == "xgboost":
                y_r   = Y_tr[:, i]
                n_pos = int(y_r.sum())
                n_neg = len(y_r) - n_pos
                base_clf.set_params(scale_pos_weight=max(n_neg / max(n_pos, 1), 1.0))
            cal_clf = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
            cal_clf.fit(X_tr, Y_tr[:, i])
            fold_probs[:, i] = cal_clf.predict_proba(X_val)[:, 1]

        oof_probs[val_idx] = fold_probs

    # Find best threshold per role from OOF predictions
    thresholds = {}
    candidates = np.arange(0.10, 0.80, 0.01)

    print(f"\n  Threshold optimisation:")
    for i, role in enumerate(ROLES):
        y_true  = Y_real[:, i]
        y_probs = oof_probs[:, i]
        floor   = THRESHOLD_FLOORS[role]

        best_t, best_f1 = floor, 0.0
        for t in candidates:
            f1 = f1_score(y_true, (y_probs >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t

        final_t = round(float(max(best_t, floor)), 3)
        thresholds[role] = final_t

        y_pred = (y_probs >= final_t).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f = f1_score(y_true, y_pred, zero_division=0)
        print(f"    {role:<16} t={final_t:.2f}  P={p:.3f}  R={r:.3f}  F1={f:.3f}")

    return thresholds, oof_probs


# ── Feature importance pruning ────────────────────────────────────────────────

def prune_by_importance(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    n_estimators: int,
    floor: float,
) -> list:

    print(f"\nFeature importance pruning (floor={floor}) …")

    importances = np.zeros(X.shape[1])
    for i, role in enumerate(ROLES):
        clf = RandomForestClassifier(
            n_estimators=200, max_features="sqrt",
            random_state=SEED, n_jobs=-1
        )
        clf.fit(X.values, Y[role].values)
        importances += clf.feature_importances_

    importances /= len(ROLES)   # mean across roles
    keep = [col for col, imp in zip(X.columns, importances) if imp >= floor]
    print(f"  Kept: {len(keep)}  |  Pruned: {X.shape[1] - len(keep)}")
    return keep


# ── Final model training ──────────────────────────────────────────────────────

def train_final_model(
    X: np.ndarray,
    Y: np.ndarray,
    n_estimators: int,
    algo: str = "rf",
    is_gt: np.ndarray = None,
    gt_oversample: int = GT_OVERSAMPLE,
    params: dict = None,
) -> list:

    n_extra = max(gt_oversample - 1, 0)
    if is_gt is not None and n_extra:
        gm = is_gt.astype(bool)
        if gm.any():
            n_real = len(is_gt)
            X = np.vstack([X] + [X[:n_real][gm]] * n_extra)
            Y = np.vstack([Y] + [Y[:n_real][gm]] * n_extra)

    print(f"\nTraining final model on full dataset ({len(X)} rows)  [algo={algo}] …")

    estimators = []
    for i, role in enumerate(ROLES):
        print(f"  Training {role} …", flush=True)
        base = build_estimator(algo, SEED, n_estimators)
        if params:
            base.set_params(**params)   # frozen tuned config
        # XGBoost: set scale_pos_weight per role
        if algo == "xgboost":
            y_r   = Y[:, i]
            n_pos = int(y_r.sum())
            n_neg = len(y_r) - n_pos
            base.set_params(scale_pos_weight=max(n_neg / max(n_pos, 1), 1.0))
        cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
        cal.fit(X, Y[:, i])
        estimators.append(cal)

    return estimators


# ── Evaluation report ─────────────────────────────────────────────────────────

def print_evaluation(Y_real: np.ndarray, oof_probs: np.ndarray, thresholds: dict) -> None:
    print("\n" + "=" * 62)
    print("FINAL EVALUATION  (5-fold CV, calibrated probabilities)")
    print("=" * 62)

    Y_pred = np.zeros_like(Y_real)
    for i, role in enumerate(ROLES):
        Y_pred[:, i] = (oof_probs[:, i] >= thresholds[role]).astype(int)

    print(f"\n  {'Role':<16} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>9}")
    print("  " + "-" * 54)
    for i, role in enumerate(ROLES):
        p = precision_score(Y_real[:, i], Y_pred[:, i], zero_division=0)
        r = recall_score(Y_real[:, i], Y_pred[:, i], zero_division=0)
        f = f1_score(Y_real[:, i], Y_pred[:, i], zero_division=0)
        s = int(Y_real[:, i].sum())
        flag = "  ◀ needs work" if f < 0.65 else ""
        print(f"  {role:<16} {p:>10.3f} {r:>8.3f} {f:>8.3f} {s:>9}{flag}")

    macro_f1 = f1_score(Y_real, Y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(Y_real, Y_pred, average="micro", zero_division=0)
    hl       = hamming_loss(Y_real, Y_pred)

    print("  " + "-" * 54)
    print(f"  {'Macro F1':<16} {macro_f1:>37.3f}")
    print(f"  {'Micro F1':<16} {micro_f1:>37.3f}")
    print(f"  {'Hamming Loss':<16} {hl:>37.3f}")
    print("=" * 62)




def train(
    data_path:    str,
    output_path:  str,
    min_support:  int,
    n_estimators: int,
    rebalance:    bool = True,
    algo:         str  = DEFAULT_ALGO,
    gt_oversample: int = GT_OVERSAMPLE,
    tune:         bool = False,
    tune_frac:    float = TUNE_FRAC,
    tune_folds:   int  = TUNE_FOLDS,
) -> None:

    X, Y, login, is_gt = load_data(data_path)

    if rebalance:
        X, Y, login, is_gt = rebalance_backend(
            X, Y, login, is_gt, target=BACKEND_TARGET_PREVALENCE
        )

    X = filter_min_support(X, min_support)

    X = filter_correlated(X, CORR_THRESHOLD)

    feat_cols_after_filter = X.columns.tolist()

    keep_cols = prune_by_importance(X, Y, n_estimators=200, floor=IMPORTANCE_FLOOR)
    X = X[keep_cols]
    print(f"  Features after pruning: {len(X.columns)}")

    feat_cols = X.columns.tolist()


    frozen_params = None
    tune_results  = None
    if tune:
        is_tune = carve_tuning_split(login, tune_frac, SEED)
        n_tune_dev = len(np.unique(login[is_tune]))
        n_rep_dev  = len(np.unique(login[~is_tune]))
        print(f"\nHeld-out tuning split (grouped by {ID_COL}):")
        print(f"  tuning:    {int(is_tune.sum()):>5} rows / {n_tune_dev} developers")
        print(f"  reporting: {int((~is_tune).sum()):>5} rows / {n_rep_dev} developers")
        assert set(np.unique(login[is_tune])).isdisjoint(
            set(np.unique(login[~is_tune]))
        ), "tuning and reporting splits share a login — leak!"

        grid = DEFAULT_PARAM_GRIDS.get(algo)
        if not grid:
            sys.exit(f"\n[ERROR] No tuning grid defined for algo '{algo}'.")
        frozen_params, tune_results = tune_hyperparameters(
            X_tune=X.values[is_tune],
            Y_tune=Y.values[is_tune],
            login_tune=login[is_tune],
            algo=algo,
            param_grid=grid,
            n_folds=tune_folds,
            seed=SEED,
        )

        rep = ~is_tune
        X_rep     = X.iloc[rep].reset_index(drop=True)
        Y_rep     = Y.iloc[rep].reset_index(drop=True)
        login_rep = login[rep]
        is_gt_rep = is_gt[rep]
    else:
        X_rep, Y_rep, login_rep, is_gt_rep = X, Y, login, is_gt


    X_aug, Y_aug = apply_smote(X_rep, Y_rep)


    thresholds, oof_probs = cv_evaluate_and_calibrate(
        X_real=X_rep.values,
        Y_real=Y_rep.values,
        X_aug=X_aug,
        Y_aug=Y_aug,
        login=login_rep,
        is_gt=is_gt_rep,
        feat_cols=feat_cols,
        n_estimators=n_estimators,
        algo=algo,
        gt_oversample=gt_oversample,
        params=frozen_params,
    )

    print_evaluation(Y_rep.values, oof_probs, thresholds)


    X_all_aug, Y_all_aug = apply_smote(X, Y) if tune else (X_aug, Y_aug)
    estimators = train_final_model(
        X_all_aug, Y_all_aug, n_estimators, algo=algo,
        is_gt=is_gt, gt_oversample=gt_oversample, params=frozen_params,
    )
    final_model = MultiLabelEnsemble(estimators, ROLES)

    # 10. Save bundle
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    bundle = {
        "model":         final_model,
        "feature_cols":  feat_cols,
        "roles":         ROLES,
        "thresholds":    thresholds,
        "tuned_params":  frozen_params,
    }

    with open(output_path, "wb") as f:
        pickle.dump(bundle, f)

    if tune_results is not None:
        trace_path = os.path.splitext(output_path)[0] + "_tuning.json"
        with open(trace_path, "w") as f:
            json.dump({
                "algo":         algo,
                "tune_frac":    tune_frac,
                "tune_folds":   tune_folds,
                "selection":    "macro_pr_auc",
                "frozen_params": frozen_params,
                "results":      tune_results,
            }, f, indent=2)
        print(f"  Tuning trace      → {trace_path}")

    print(f"\n{'=' * 62}")
    print(f"  Model saved       → {output_path}")
    print(f"  Feature columns   → {len(feat_cols)}")
    print(f"  Thresholds        → {thresholds}")
    if frozen_params is not None:
        print(f"  Tuned params      → {frozen_params}")
    print(f"{'=' * 62}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the technical roles classifier with full improvements."
    )
    parser.add_argument(
        "--data", type=str, default="training_data.csv",
        help="Training CSV (default: training_data.csv)"
    )
    parser.add_argument(
        "--output", type=str,
        default="models/technical_roles_model_improved.pkl",
        help="Output model path"
    )
    parser.add_argument(
        "--min-support", type=int, default=MIN_SUPPORT,
        help=f"Min rows a feature must appear in (default: {MIN_SUPPORT})"
    )
    parser.add_argument(
        "--n-estimators", type=int, default=N_ESTIMATORS,
        help=f"Number of RF trees (default: {N_ESTIMATORS})"
    )
    parser.add_argument(
        "--algo", type=str, default=DEFAULT_ALGO,
        choices=["rf", "extra_trees", "lgbm", "xgboost"],
        help=(
            "Base estimator algorithm (default: rf).\n"
            "  rf          — RandomForest (current default, stable)\n"
            "  extra_trees — ExtraTrees (better on sparse high-dim features)\n"
            "  lgbm        — LightGBM  (fastest, best on large sparse datasets; pip install lightgbm)\n"
            "  xgboost     — XGBoost   (solid alternative; pip install xgboost)"
        )
    )
    parser.add_argument(
        "--no-rebalance", dest="rebalance", action="store_false",
        help="Disable Backend downsampling (enabled by default)"
    )
    parser.add_argument(
        "--gt-oversample", type=int, default=GT_OVERSAMPLE,
        help=(
            f"In-fold oversample factor for is_ground_truth rows "
            f"(default: {GT_OVERSAMPLE}). 2 = each SO row appears twice in a "
            f"training fold. 1 disables oversampling."
        )
    )
    parser.add_argument(
        "--tune", action="store_true",
        help=(
            "Tune hyperparameters on a held-out, login-grouped split carved off "
            "the training data (disjoint from the 5 reporting folds). The frozen "
            "config is used for the reporting CV and the final model."
        )
    )
    parser.add_argument(
        "--tune-frac", type=float, default=TUNE_FRAC,
        help=f"Fraction of login groups reserved for tuning (default: {TUNE_FRAC})"
    )
    parser.add_argument(
        "--tune-folds", type=int, default=TUNE_FOLDS,
        help=f"Inner grouped-CV folds used to score each config (default: {TUNE_FOLDS})"
    )
    parser.set_defaults(rebalance=True)
    args = parser.parse_args()

    train(
        data_path=args.data,
        output_path=args.output,
        min_support=args.min_support,
        n_estimators=args.n_estimators,
        rebalance=args.rebalance,
        algo=args.algo,
        gt_oversample=args.gt_oversample,
        tune=args.tune,
        tune_frac=args.tune_frac,
        tune_folds=args.tune_folds,
    )