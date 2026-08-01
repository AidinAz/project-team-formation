"""
evaluate_thesis.py
------------------
Rigorous, reproducible evaluation of the developer-role classifiers, intended
for the thesis evaluation chapter. Complements test_normal_developers.py by
adding the statistics a defence will ask for:

  * Full multi-label metric suite  — subset (exact-match) accuracy, Hamming
    loss, micro/macro/weighted F1, coverage pass-rate (expected ⊆ predicted),
    and per-label precision/recall/F1 with support.
  * Threshold-independent ranking  — per-label ROC-AUC and PR-AUC (average
    precision), plus macro averages.
  * Probability calibration        — Brier score, Expected Calibration Error
    (ECE), and a reliability table. (Your team_coverage formula multiplies
    these probabilities, so calibration matters downstream.)
  * Uncertainty                    — bootstrap 95% confidence intervals on the
    headline metrics (resampling developers).
  * Significance                   — exact McNemar test AND a paired-bootstrap
    CI on the macro-F1 difference for a chosen model pair (default v5 vs v6).

This script DOES NOT fetch from GitHub. It reads the cached feature JSONs in
output_features/ so results are reproducible. Populate that cache first with:

    python test_normal_developers.py            # fetches + caches features

Then:

    python evaluate_thesis.py
    python evaluate_thesis.py --models v5 v6 --pair v5 v6 --bootstrap 2000
    python evaluate_thesis.py --save-prefix thesis_eval

Outputs (CSV/JSON) are written with the --save-prefix so you can plot reliability
diagrams and PR curves directly in the thesis.
"""

import os
import sys
import csv
import json
import math
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        roc_auc_score, average_precision_score,
        hamming_loss, accuracy_score,
    )
except ImportError:
    sys.exit("\n[ERROR] scikit-learn is required: pip install scikit-learn\n")

import classifier as clf_module
from test_normal_developers import GROUND_TRUTH, ROLES, MODEL_PATHS

RNG = np.random.default_rng(12345)   # fixed seed → reproducible bootstrap


# ── Data loading ────────────────────────────────────────────────────────────

def _cached_raw(login: str) -> dict | None:
    path = os.path.join("output_features", f"{login}_features.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def build_arrays(model_path: str):
    """
    Run one model over every developer that has cached features.
    Returns (logins, Y_true, Y_prob, Y_pred) where each Y_* is an (n × |ROLES|)
    array aligned to ROLES, or None if the model file is missing.
    """
    if not os.path.exists(model_path):
        return None
    bundle   = clf_module.load_model(model_path)
    feat_cols = bundle["feature_cols"]

    logins, yt, yp, yhat = [], [], [], []
    for login, meta in GROUND_TRUTH.items():
        raw = _cached_raw(login)
        if raw is None:
            continue
        features = {col: float(raw.get(col, 0)) for col in feat_cols}
        try:
            predicted, probs = clf_module.classify(features, bundle)
        except Exception:
            continue
        expected = set(meta["expected"])
        predicted = set(predicted)
        logins.append(login)
        yt.append([1 if r in expected else 0 for r in ROLES])
        yp.append([float(probs.get(r, 0.0)) for r in ROLES])
        yhat.append([1 if r in predicted else 0 for r in ROLES])

    if not logins:
        return None
    return logins, np.array(yt), np.array(yp), np.array(yhat)


# ── Metrics ───────────────────────────────────────────────────────────────────

def coverage_pass_rate(Yt: np.ndarray, Yh: np.ndarray) -> float:
    """expected ⊆ predicted, per developer (matches the old 'pass' metric)."""
    ok = 0
    for t, h in zip(Yt, Yh):
        exp = set(np.where(t == 1)[0])
        pred = set(np.where(h == 1)[0])
        ok += int(exp.issubset(pred) if exp else len(pred) == 0)
    return ok / len(Yt)


def core_metrics(Yt: np.ndarray, Yh: np.ndarray) -> dict:
    return {
        "subset_accuracy": accuracy_score(Yt, Yh),            # exact match
        "hamming_loss":    hamming_loss(Yt, Yh),
        "micro_f1":        f1_score(Yt, Yh, average="micro",    zero_division=0),
        "macro_f1":        f1_score(Yt, Yh, average="macro",    zero_division=0),
        "weighted_f1":     f1_score(Yt, Yh, average="weighted", zero_division=0),
        "coverage_pass":   coverage_pass_rate(Yt, Yh),
    }


def per_label_table(Yt, Yp, Yh) -> dict:
    out = {}
    for j, role in enumerate(ROLES):
        t = Yt[:, j]; p = Yp[:, j]; h = Yh[:, j]
        support = int(t.sum())
        prec = precision_score(t, h, zero_division=0)
        rec  = recall_score(t, h, zero_division=0)
        f1   = f1_score(t, h, zero_division=0)
        # threshold-independent — undefined if only one class present
        both = len(np.unique(t)) == 2
        roc  = roc_auc_score(t, p) if both else float("nan")
        ap   = average_precision_score(t, p) if both else float("nan")
        out[role] = {"support": support, "precision": prec, "recall": rec,
                     "f1": f1, "roc_auc": roc, "pr_auc": ap}
    return out


def macro_auc(per_label: dict) -> tuple[float, float]:
    rocs = [v["roc_auc"] for v in per_label.values() if not math.isnan(v["roc_auc"])]
    aps  = [v["pr_auc"]  for v in per_label.values() if not math.isnan(v["pr_auc"])]
    return (np.mean(rocs) if rocs else float("nan"),
            np.mean(aps)  if aps  else float("nan"))


def calibration(Yt: np.ndarray, Yp: np.ndarray, bins: int = 10) -> dict:
    """
    Pooled one-vs-rest calibration over all (developer, role) decisions.
    Returns Brier score, ECE, and per-bin reliability data.
    """
    p = Yp.flatten().astype(float)
    y = Yt.flatten().astype(float)
    brier = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, bins + 1)
    rows, ece, n = [], 0.0, len(p)
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p < hi if b < bins - 1 else p <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin": f"[{lo:.1f},{hi:.1f})", "count": 0,
                         "avg_conf": float("nan"), "accuracy": float("nan")})
            continue
        conf = float(p[mask].mean())
        acc  = float(y[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        rows.append({"bin": f"[{lo:.1f},{hi:.1f})", "count": cnt,
                     "avg_conf": conf, "accuracy": acc})
    return {"brier": brier, "ece": ece, "bins": rows}


# ── Bootstrap & significance ───────────────────────────────────────────────────

def bootstrap_ci(Yt, Yh, metric_fn, n_boot: int, alpha: float = 0.05) -> tuple:
    n = len(Yt)
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        vals.append(metric_fn(Yt[idx], Yh[idx]))
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return lo, hi


def mcnemar_exact(pass_a: np.ndarray, pass_b: np.ndarray) -> dict:
    """
    Paired exact McNemar test on per-developer pass/fail vectors.
    b = A passes, B fails ; c = A fails, B passes.
    Two-sided exact p-value from the binomial(n=b+c, 0.5).
    """
    b = int(np.sum(pass_a & ~pass_b))
    c = int(np.sum(~pass_a & pass_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p = min(1.0, 2.0 * tail)
    return {"b": b, "c": c, "p_value": p}


def paired_bootstrap_diff(Yt, Yh_a, Yh_b, metric_fn, n_boot: int,
                          alpha: float = 0.05) -> dict:
    """95% CI on metric(B) − metric(A) using the SAME resampled developers."""
    n = len(Yt)
    diffs = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        diffs.append(metric_fn(Yt[idx], Yh_b[idx]) - metric_fn(Yt[idx], Yh_a[idx]))
    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return {"mean_diff": float(np.mean(diffs)), "ci_low": lo, "ci_high": hi,
            "significant": (lo > 0) or (hi < 0)}


# ── Reporting ───────────────────────────────────────────────────────────────────

def evaluate_all(active: dict, n_boot: int, bins: int) -> dict:
    out = {}
    for label, path in active.items():
        arr = build_arrays(path)
        if arr is None:
            print(f"  [skip] {label}: model file or features missing")
            continue
        logins, Yt, Yp, Yh = arr
        core = core_metrics(Yt, Yh)
        pl   = per_label_table(Yt, Yp, Yh)
        mroc, mpr = macro_auc(pl)
        cal  = calibration(Yt, Yp, bins)
        ci_macro = bootstrap_ci(Yt, Yh, lambda a, b: f1_score(a, b, average="macro", zero_division=0), n_boot)
        ci_micro = bootstrap_ci(Yt, Yh, lambda a, b: f1_score(a, b, average="micro", zero_division=0), n_boot)
        ci_subset = bootstrap_ci(Yt, Yh, accuracy_score, n_boot)
        out[label] = {
            "logins": logins, "Yt": Yt, "Yp": Yp, "Yh": Yh,
            "core": core, "per_label": pl,
            "macro_roc_auc": mroc, "macro_pr_auc": mpr,
            "calibration": cal,
            "ci": {"macro_f1": ci_macro, "micro_f1": ci_micro, "subset_acc": ci_subset},
        }
    return out


def fmt(x, nan="  — "):
    return nan if (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def report(res: dict, pair: list, n_boot: int) -> None:
    print("\n" + "=" * 78)
    print("MULTI-LABEL METRICS  (n = developers with cached features)")
    print("=" * 78)
    print(f"{'model':<22}{'subAcc':>8}{'hammL':>8}{'microF1':>9}"
          f"{'macroF1':>9}{'wF1':>7}{'cover':>7}{'mROC':>7}{'mPR':>7}")
    print("-" * 78)
    for label, r in res.items():
        c = r["core"]
        print(f"{label:<22}{c['subset_accuracy']:>8.3f}{c['hamming_loss']:>8.3f}"
              f"{c['micro_f1']:>9.3f}{c['macro_f1']:>9.3f}{c['weighted_f1']:>7.3f}"
              f"{c['coverage_pass']:>7.3f}{fmt(r['macro_roc_auc']):>7}{fmt(r['macro_pr_auc']):>7}")

    print("\n95% bootstrap CIs  ({} resamples):".format(n_boot))
    for label, r in res.items():
        ci = r["ci"]
        print(f"  {label:<22} macroF1 {r['core']['macro_f1']:.3f} "
              f"[{ci['macro_f1'][0]:.3f},{ci['macro_f1'][1]:.3f}]   "
              f"microF1 [{ci['micro_f1'][0]:.3f},{ci['micro_f1'][1]:.3f}]   "
              f"subAcc [{ci['subset_acc'][0]:.3f},{ci['subset_acc'][1]:.3f}]")

    print("\n" + "=" * 78)
    print("PER-LABEL  (precision / recall / F1 / support / ROC-AUC / PR-AUC)")
    print("=" * 78)
    for label, r in res.items():
        print(f"\n  {label}")
        print(f"    {'role':<14}{'prec':>7}{'rec':>7}{'f1':>7}{'sup':>6}{'ROC':>8}{'PR':>8}")
        for role in ROLES:
            v = r["per_label"][role]
            print(f"    {role:<14}{v['precision']:>7.3f}{v['recall']:>7.3f}"
                  f"{v['f1']:>7.3f}{v['support']:>6}{fmt(v['roc_auc']):>8}{fmt(v['pr_auc']):>8}")

    print("\n" + "=" * 78)
    print("CALIBRATION  (pooled one-vs-rest; lower Brier/ECE = better)")
    print("=" * 78)
    for label, r in res.items():
        cal = r["calibration"]
        print(f"  {label:<22} Brier={cal['brier']:.4f}   ECE={cal['ece']:.4f}")

    # Pairwise significance
    a_key = next((k for k in res if pair[0].lower() in k.lower()), None)
    b_key = next((k for k in res if pair[1].lower() in k.lower()), None)
    if a_key and b_key and a_key != b_key:
        A, B = res[a_key], res[b_key]
        pass_a = np.array([
            set(np.where(t == 1)[0]).issubset(set(np.where(h == 1)[0]))
            for t, h in zip(A["Yt"], A["Yh"])])
        pass_b = np.array([
            set(np.where(t == 1)[0]).issubset(set(np.where(h == 1)[0]))
            for t, h in zip(B["Yt"], B["Yh"])])
        mc = mcnemar_exact(pass_a, pass_b)
        pb = paired_bootstrap_diff(
            B["Yt"], A["Yh"], B["Yh"],
            lambda a, b: f1_score(a, b, average="macro", zero_division=0), n_boot)
        print("\n" + "=" * 78)
        print(f"SIGNIFICANCE  {a_key}  vs  {b_key}")
        print("=" * 78)
        print(f"  McNemar (coverage pass/fail): b={mc['b']} (only {a_key} passes), "
              f"c={mc['c']} (only {b_key} passes), exact p = {mc['p_value']:.4f}")
        verdict = "SIGNIFICANT" if mc["p_value"] < 0.05 else "not significant (p≥0.05)"
        print(f"    → difference is {verdict}")
        sig = "excludes 0 → SIGNIFICANT" if pb["significant"] else "includes 0 → not significant"
        print(f"  Paired-bootstrap macroF1 diff ({b_key}−{a_key}): "
              f"{pb['mean_diff']:+.3f}  95% CI [{pb['ci_low']:+.3f},{pb['ci_high']:+.3f}]  → {sig}")
    else:
        print(f"\n[note] could not match pair {pair} among tested models.")


def save_outputs(res: dict, prefix: str) -> None:
    # summary json (drop bulky arrays)
    summary = {}
    for label, r in res.items():
        summary[label] = {
            "core": r["core"],
            "macro_roc_auc": r["macro_roc_auc"], "macro_pr_auc": r["macro_pr_auc"],
            "calibration": {"brier": r["calibration"]["brier"], "ece": r["calibration"]["ece"]},
            "ci": r["ci"], "per_label": r["per_label"],
        }
    with open(f"{prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else o)

    with open(f"{prefix}_per_label.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "role", "support", "precision", "recall", "f1", "roc_auc", "pr_auc"])
        for label, r in res.items():
            for role in ROLES:
                v = r["per_label"][role]
                w.writerow([label, role, v["support"], f"{v['precision']:.4f}",
                            f"{v['recall']:.4f}", f"{v['f1']:.4f}",
                            "" if math.isnan(v["roc_auc"]) else f"{v['roc_auc']:.4f}",
                            "" if math.isnan(v["pr_auc"]) else f"{v['pr_auc']:.4f}"])

    with open(f"{prefix}_calibration.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "bin", "count", "avg_conf", "accuracy"])
        for label, r in res.items():
            for row in r["calibration"]["bins"]:
                w.writerow([label, row["bin"], row["count"],
                            "" if math.isnan(row["avg_conf"]) else f"{row['avg_conf']:.4f}",
                            "" if math.isnan(row["accuracy"]) else f"{row['accuracy']:.4f}"])

    with open(f"{prefix}_per_developer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "login", "expected", "predicted"] + [f"prob_{r}" for r in ROLES])
        for label, r in res.items():
            for i, login in enumerate(r["logins"]):
                exp  = "|".join(ROLES[j] for j in np.where(r["Yt"][i] == 1)[0])
                pred = "|".join(ROLES[j] for j in np.where(r["Yh"][i] == 1)[0])
                w.writerow([label, login, exp, pred] + [f"{p:.4f}" for p in r["Yp"][i]])

    print(f"\nSaved: {prefix}_summary.json, {prefix}_per_label.csv, "
          f"{prefix}_calibration.csv, {prefix}_per_developer.csv")


# ── Main ────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Thesis-grade evaluation of role classifiers.")
    ap.add_argument("--models", nargs="+", default=None, metavar="LABEL",
                    help="Only test models whose label contains these strings.")
    ap.add_argument("--pair", nargs=2, default=["v5", "v6"], metavar=("A", "B"),
                    help="Model pair for significance testing (default: v5 v6).")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="Bootstrap resamples for CIs / paired diff (default 2000).")
    ap.add_argument("--bins", type=int, default=10, help="Calibration bins (default 10).")
    ap.add_argument("--save-prefix", type=str, default="thesis_eval",
                    help="Prefix for output CSV/JSON files.")
    args = ap.parse_args()

    active = {l: p for l, p in MODEL_PATHS.items()
              if args.models is None or any(f.lower() in l.lower() for f in args.models)}
    if not active:
        sys.exit(f"[ERROR] no models matched {args.models}. Available: {list(MODEL_PATHS)}")

    res = evaluate_all(active, args.bootstrap, args.bins)
    if not res:
        sys.exit("[ERROR] No models evaluated. Run test_normal_developers.py first "
                 "to populate output_features/, and ensure model .pkl files exist.")

    report(res, args.pair, args.bootstrap)
    save_outputs(res, args.save_prefix)
    print("\n" + "=" * 78)
    print("Note: subset_accuracy/Hamming/micro+macro F1 penalise false positives; "
          "coverage_pass does not.\nReport the former as primary; keep coverage_pass "
          "only for continuity with the older test.")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
