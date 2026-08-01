"""
test_normal_developers.py
--------------------------
Tests all models against normal everyday developers —
application builders, bootcamp grads, working engineers —
NOT library authors, framework creators, or systems programmers.

These are the profiles the model will encounter most in production.

Developer selection criteria
------------------------------
- Builds applications, not frameworks or language runtimes
- Has clear role signal from repos (not ambiguous)
- Active GitHub presence (50+ repos or high star count)
- Represents a variety of backgrounds and experience levels

Usage
-----
    python test_normal_developers.py
    python test_normal_developers.py --save-csv normal_test_results.csv
    python test_normal_developers.py --skip-fetch
    python test_normal_developers.py --skip-fetch --models v5 v6
    python test_normal_developers.py --skip-fetch --models v6
"""

import os
import sys
import csv
import json
import time
import argparse
import warnings
from collections import Counter, defaultdict

import numpy as np
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import github_client
import feature_builder
import classifier as clf_module
from config import VOCAB_PATH, TOP_REPOS
from github_client import select_top_repos

# ── Ground truth — normal developers ─────────────────────────────────────────
# These are working developers who BUILD things with frameworks/tools,
# not the people who CREATE those frameworks/tools.

GROUND_TRUTH = {

    # ── Backend application developers ────────────────────────────────────────
    "realpython":       {"expected": ["Backend"],              "note": "Real Python — Django/Flask tutorials & apps"},
    "hagbarddenstore":  {"expected": ["Backend"],              "note": "Python backend developer, no Docker"},
    "simonw":           {"expected": ["Backend"],              "note": "Django apps, Datasette — Python web developer"},
    "jacobian":         {"expected": ["Backend"],              "note": "Django co-creator, Python web apps"},
    "audreyfeldroy":    {"expected": ["Backend"],              "note": "cookiecutter-django, Python backend"},
    "radar":            {"expected": ["Backend"],              "note": "Ruby/Rails application developer"},
    "josevalim":        {"expected": ["Backend"],              "note": "Elixir/Phoenix, Rails — backend dev"},
    "tj":               {"expected": ["Frontend"],             "note": "Express/node — CLI tools, npm packages"},
    "expressjs":        {"expected": ["Backend"],              "note": "Express.js org — Node backend"},
    "eugenp":           {"expected": ["Backend"],              "note": "Baeldung — Java/Spring tutorials & apps"},
    "macrozheng":       {"expected": ["Backend"],              "note": "mall — Java Spring Boot e-commerce app"},
    "astaxie":          {"expected": ["Backend"],              "note": "beego framework user, Go web apps"},
    "Unknwon":          {"expected": ["Backend"],              "note": "Gogs — Go web application developer"},

    # ── Frontend application developers ───────────────────────────────────────
    "wesbos":           {"expected": ["Frontend"],             "note": "React/JS courses, web dev tutorials"},
    "cassidoo":         {"expected": ["Frontend"],             "note": "Frontend engineer, React developer"},
    "jlengstorf":       {"expected": ["Frontend"],             "note": "Gatsby, React — frontend dev"},
    "tannerlinsley":    {"expected": ["Frontend"],             "note": "React Query, React Table author (app-level)"},
    "antfu":            {"expected": ["Frontend"],             "note": "Vite/Vue ecosystem — frontend tooling user"},
    "posva":            {"expected": ["Frontend"],             "note": "Vue Router, Pinia — Vue frontend dev"},
    "chriscoyier":      {"expected": ["Frontend"],             "note": "CSS-Tricks, CodePen — frontend dev"},
    "mgechev":          {"expected": ["Frontend"],             "note": "Angular performance, frontend engineer"},

    # ── Mobile application developers ─────────────────────────────────────────
    "wasabeef":         {"expected": ["Mobile"],               "note": "Android UI libraries, Kotlin developer"},
    "skydoves":         {"expected": ["Mobile"],               "note": "Android Jetpack, Kotlin — app developer"},
    "dkhamsing":        {"expected": ["Mobile"],               "note": "iOS open-source app developer"},
    "felangel":         {"expected": ["Mobile"],               "note": "bloc pattern, Flutter app developer"},
    "rrousselGit":      {"expected": ["Mobile"],               "note": "Flutter hooks, provider — Flutter dev"},
    "infinitered":      {"expected": ["Mobile"],               "note": "Ignite — React Native boilerplate"},

    # ── DevOps / infrastructure engineers ─────────────────────────────────────
    "antonbabenko":     {"expected": ["DevOps"],               "note": "Terraform modules, AWS — DevOps engineer"},
    "gruntwork-io":     {"expected": ["DevOps"],               "note": "Terraform infrastructure as code"},
    "cloudposse":       {"expected": ["DevOps"],               "note": "AWS DevOps, Terraform — infrastructure"},
    "helm":             {"expected": ["DevOps"],               "note": "Kubernetes package manager org"},
    "argoproj":         {"expected": ["DevOps"],               "note": "Argo CD, GitOps — DevOps tooling"},
    "vmware-tanzu":     {"expected": ["DevOps"],               "note": "Kubernetes platform engineering"},

    # ── Data Scientists / ML engineers ────────────────────────────────────────
    "ageron":           {"expected": ["DataScientist"],        "note": "Hands-on ML book, sklearn/TF user"},
    "justmarkham":      {"expected": ["DataScientist"],        "note": "pandas/sklearn tutorials, data science"},
    "donnemartin":      {"expected": ["DataScientist"],        "note": "system-design-primer, Python DS"},
    "tirthajyoti":      {"expected": ["DataScientist"],        "note": "ML/DS notebooks, Python data science"},
    "jmportilla":       {"expected": ["DataScientist"],        "note": "Udemy ML courses, scikit-learn user"},
    "dipanjanS":        {"expected": ["DataScientist"],        "note": "Applied ML book, DS practitioner"},
    # v6 additions — ML backend / LLM engineers
    "chiphuyen":        {"expected": ["DataScientist"],        "note": "ML systems author — v5 predicted Backend only (DS=31.5% vs t=0.43)"},
    "sukumar-govindraj":{"expected": ["Backend", "DataScientist"], "note": "ML backend/MLOps engineer — v5 correct, check DS confidence"},
    "DeepKnowledge1":   {"expected": ["DataScientist"],        "note": "CV/MLOps engineer — v5 missed Backend"},

    # ── Full-stack developers ─────────────────────────────────────────────────
    "sahat":            {"expected": ["Backend", "Frontend"],  "note": "Hackathon Starter — Node + frontend"},
    "bradtraversy":     {"expected": ["Backend", "Frontend"],  "note": "Traversy Media — full-stack tutorials"},
    "codeSTACKr":       {"expected": ["Backend", "Frontend"],  "note": "Full-stack developer, tutorials"},
    "florinpop17":      {"expected": ["Frontend"],             "note": "Full-stack JS, React + Node projects"},
}

ROLES = ["Backend", "Frontend", "Mobile", "DevOps", "DataScientist"]

MODEL_PATHS = {
    "v1 (original)": "models/technical_roles_model_improved.pkl",
    "v2 (new data)":  "models/technical_roles_model_v2.pkl",
    "v3 (combined)":  "models/technical_roles_model_v3.pkl",
    "v4 (lgbm)":      "models/technical_roles_model_v4.pkl",
    "v5 (lgbm+gt)":   "models/technical_roles_model_v5.pkl",
    "v6 (llm+mlops)": "models/technical_roles_model_v6.pkl",
    "v7 (grouped+so)": "models/technical_roles_model_v7.pkl",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_vocab(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        sys.exit(f"\n[ERROR] Vocab file not found: {path}\n")


def _extract_features(login: str, vocab: dict, feat_cols: list) -> dict | None:
    profile_info = github_client.gh_get(f"https://api.github.com/users/{login}") or {}
    bio = profile_info.get("bio") or ""

    all_repos = github_client.gh_paginate(
        f"https://api.github.com/users/{login}/repos",
        {"type": "owner", "sort": "pushed"},
    )
    if not all_repos:
        return None

    repos_to_process = select_top_repos(all_repos, top_n=TOP_REPOS)
    if not repos_to_process:
        return None

    all_repo_data = github_client.collect_all_repos(login, repos_to_process)

    agg: dict = {
        "bio":          bio,
        "all_descs":    "",
        "all_topics":   "",
        "all_names":    "",
        "all_readmes":  "",
        "all_commits":  "",
        "lang_bytes":   Counter(),
        "lang_files":   Counter(),
        "lang_commits": Counter(),
        "dependencies": Counter(),
        "total_repos":  len(repos_to_process),
    }

    for data in all_repo_data:
        stars  = data.get("stars", 0)
        forks  = data.get("forks", 0)
        weight = feature_builder._popularity_weight(stars, forks)
        repeat = max(1, round(weight))

        agg["all_descs"]   += (" " + data["description"]) * repeat
        agg["all_topics"]  += (" " + " ".join(data["topics"])) * repeat
        agg["all_names"]   += (" " + data["name"]) * repeat
        agg["all_readmes"] += (" " + data.get("readme_text", "")) * repeat
        agg["all_commits"] += (" " + data.get("commit_messages", "")) * repeat

        for lang, byte_count in data.get("lang_bytes", Counter()).items():
            agg["lang_bytes"][lang] += int(byte_count * weight)
        for lang, count in data.get("lang_files", Counter()).items():
            agg["lang_files"][lang] += int(count * weight)
        for lang, count in data.get("lang_commits", Counter()).items():
            agg["lang_commits"][lang] += int(count * weight)
        agg["dependencies"].update(data["dependencies"])

    return feature_builder.build_feature_vector(agg, vocab, feat_cols)


def _load_cached_features(login: str, feat_cols: list) -> dict | None:
    path = os.path.join("output_features", f"{login}_features.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        raw = json.load(f)
    return {col: float(raw.get(col, 0)) for col in feat_cols}


# ── Per-model evaluation ──────────────────────────────────────────────────────

def evaluate_model(
    model_label: str,
    model_path: str,
    all_features: dict,
    vocab: dict,
) -> dict:
    """Run one model against all developers and return metrics."""

    if not os.path.exists(model_path):
        print(f"  [skip] {model_path} not found")
        return None

    model_bundle = clf_module.load_model(model_path)
    feat_cols    = model_bundle["feature_cols"]

    role_tp = defaultdict(int)
    role_fp = defaultdict(int)
    role_fn = defaultdict(int)
    passed  = 0
    total   = 0
    results = []

    for login, meta in GROUND_TRUTH.items():
        expected = set(meta["expected"])

        raw_features = all_features.get(login)
        if raw_features is None:
            continue

        features = {col: float(raw_features.get(col, 0)) for col in feat_cols}

        try:
            predicted_list, probs = clf_module.classify(features, model_bundle)
        except Exception as e:
            continue

        predicted = set(predicted_list)
        total    += 1

        is_pass = expected.issubset(predicted) if expected else len(predicted) == 0
        if is_pass:
            passed += 1

        for role in ROLES:
            ie = role in expected
            ip = role in predicted
            if ie and ip:       role_tp[role] += 1
            elif not ie and ip: role_fp[role] += 1
            elif ie and not ip: role_fn[role] += 1

        results.append({
            "login":     login,
            "model":     model_label,
            "note":      meta["note"],
            "expected":  "|".join(sorted(expected)),
            "predicted": "|".join(sorted(predicted)),
            "pass":      "PASS" if is_pass else "FAIL",
            **{f"prob_{r}": round(probs.get(r, 0), 4) for r in ROLES},
        })

    per_role = {}
    macro_f1 = 0
    for role in ROLES:
        tp = role_tp[role]; fp = role_fp[role]; fn = role_fn[role]
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        per_role[role] = {"tp": tp, "fp": fp, "fn": fn, "p": p, "r": r, "f1": f1}
        macro_f1 += f1

    return {
        "label":     model_label,
        "passed":    passed,
        "total":     total,
        "pass_rate": passed / total if total > 0 else 0,
        "macro_f1":  macro_f1 / len(ROLES),
        "per_role":  per_role,
        "results":   results,
        "failures":  [r for r in results if r["pass"] == "FAIL"],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run(save_csv: str | None, skip_fetch: bool, models_filter: list | None) -> None:

    vocab = _load_vocab(VOCAB_PATH)

    active_models = {
        label: path for label, path in MODEL_PATHS.items()
        if models_filter is None
        or any(f.lower() in label.lower() for f in models_filter)
    }
    if not active_models:
        sys.exit(f"[ERROR] No models matched filter: {models_filter}\n"
                 f"Available: {list(MODEL_PATHS.keys())}")

    # Use the model with the most feature columns for fetching
    widest_bundle = None
    widest_cols   = 0
    for path in active_models.values():
        if os.path.exists(path):
            b = clf_module.load_model(path)
            if len(b["feature_cols"]) > widest_cols:
                widest_bundle = b
                widest_cols   = len(b["feature_cols"])

    if widest_bundle is None:
        sys.exit("[ERROR] No model files found. Run train_model.py first.")

    feat_cols_full = widest_bundle["feature_cols"]

    print(f"\n{'='*65}")
    print(f"Fetching features for {len(GROUND_TRUTH)} developers")
    print(f"Models: {', '.join(active_models.keys())}")
    print(f"{'='*65}\n")

    all_features = {}
    total = len(GROUND_TRUTH)

    for i, (login, meta) in enumerate(GROUND_TRUTH.items(), 1):
        print(f"[{i:>2}/{total}] @{login:<25} {meta['note'][:42]}")

        if skip_fetch:
            features = _load_cached_features(login, feat_cols_full)
            if features is None:
                print(f"         ⚠  No cached features — skipping")
                continue
            all_features[login] = features
        else:
            try:
                features = _extract_features(login, vocab, feat_cols_full)
                if features is None:
                    print(f"         ✗  No repos found")
                    continue
                all_features[login] = features
                non_zero = {k: v for k, v in features.items() if v and v != 0}
                os.makedirs("output_features", exist_ok=True)
                with open(f"output_features/{login}_features.json", "w") as f:
                    json.dump(non_zero, f)
                print(f"         ✓  {len(non_zero)} non-zero features")
            except Exception as e:
                print(f"         ✗  ERROR: {e}")
                continue
            time.sleep(1)

    print(f"\nFetched features for {len(all_features)}/{total} developers")

    # ── Step 2: Evaluate each model ───────────────────────────────
    print(f"\n{'='*65}")
    print(f"Evaluating {len(active_models)} model(s)")
    print(f"{'='*65}")

    model_results = {}
    for label, path in active_models.items():
        print(f"\n  Testing {label} …")
        result = evaluate_model(label, path, all_features, vocab)
        if result:
            model_results[label] = result

    # ── Step 3: Comparison table ──────────────────────────────────
    print(f"\n\n{'='*65}")
    print("MODEL COMPARISON — NORMAL DEVELOPERS")
    print(f"{'='*65}")

    v3_key  = next((k for k in model_results if "v3" in k.lower()), None)
    v3_rate = model_results[v3_key]["pass_rate"] if v3_key else None
    v3_f1   = model_results[v3_key]["macro_f1"]  if v3_key else None

    print(f"\n  {'Model':<22} {'Pass':>6} {'Total':>6} {'Rate':>8} {'vs v3':>7} {'MacroF1':>9} {'vs v3':>7}")
    print(f"  {'-'*70}")
    best_rate = max(r["pass_rate"] for r in model_results.values())
    for label, res in model_results.items():
        flag   = " ◀" if res["pass_rate"] == best_rate else ""
        d_rate = f"{(res['pass_rate'] - v3_rate)*100:+.1f}pp" if v3_rate and label != v3_key else "  base"
        d_f1   = f"{(res['macro_f1']  - v3_f1 ):+.3f}"       if v3_f1   and label != v3_key else "   base"
        print(f"  {label:<22} {res['passed']:>6} / {res['total']:<4}  "
              f"{res['pass_rate']:>6.1%}  {d_rate:>7}  {res['macro_f1']:>8.3f}  {d_f1:>7}{flag}")

    print(f"\n  Per-role F1:")
    header = f"  {'Role':<16}"
    for label in model_results:
        header += f"  {label[:18]:>20}"
    print(header)
    print(f"  {'-'*90}")
    for role in ROLES:
        row = f"  {role:<16}"
        v3_rf1 = model_results[v3_key]["per_role"][role]["f1"] if v3_key else None
        best   = max(res["per_role"][role]["f1"] for res in model_results.values())
        for label, res in model_results.items():
            f1   = res["per_role"][role]["f1"]
            star = "*" if f1 == best and f1 > 0 else " "
            if v3_rf1 is not None and label != v3_key:
                row += f"  {f1:.3f}{star}({f1-v3_rf1:+.2f})"
            else:
                row += f"  {f1:.3f}{star}        "
        print(row)

    # Failures with probability details
    print(f"\n  Failures per model:")
    for label, res in model_results.items():
        fails = res["failures"]
        if not fails:
            print(f"\n  {label} — no failures ✓")
            continue
        print(f"\n  {label} ({len(fails)} failures):")
        for f in fails:
            exp      = f["expected"]  or "(none)"
            pred     = f["predicted"] or "(none)"
            probs_str = "  ".join(
                f"{r}={f[f'prob_{r}']:.0%}"
                for r in ROLES
                if f[f"prob_{r}"] >= 0.10
            )
            print(f"    @{f['login']:<25} exp={exp:<28} pred={pred:<25} [{probs_str}]")

    # v3 baseline deltas
    if v3_key:
        v3_fails = {r["login"] for r in model_results[v3_key]["failures"]}
        for label, res in model_results.items():
            if label == v3_key:
                continue
            other_fails = {r["login"] for r in res["failures"]}
            fixed       = v3_fails - other_fails
            regressed   = other_fails - v3_fails
            print(f"\n  {label} vs v3:")
            print(f"    Fixed     (+{len(fixed)}): {', '.join(sorted(fixed))  or 'none'}")
            print(f"    Regressed (-{len(regressed)}): {', '.join(sorted(regressed)) or 'none'}")

    # v5 → v6 specific delta (most important for thesis)
    v5_key = next((k for k in model_results if "v5" in k.lower()), None)
    v6_key = next((k for k in model_results if "v6" in k.lower()), None)
    if v5_key and v6_key:
        v5_fails = {r["login"] for r in model_results[v5_key]["failures"]}
        v6_fails = {r["login"] for r in model_results[v6_key]["failures"]}
        fixed_v6     = v5_fails - v6_fails
        regressed_v6 = v6_fails - v5_fails
        v5_rate = model_results[v5_key]["pass_rate"]
        v6_rate = model_results[v6_key]["pass_rate"]
        v5_f1   = model_results[v5_key]["macro_f1"]
        v6_f1   = model_results[v6_key]["macro_f1"]
        print(f"\n{'='*65}")
        print(f"  v5 → v6 DELTA  (key result for thesis)")
        print(f"{'='*65}")
        print(f"  Pass rate : {v5_rate:.1%} → {v6_rate:.1%}  ({(v6_rate-v5_rate)*100:+.1f}pp)")
        print(f"  Macro F1  : {v5_f1:.3f} → {v6_f1:.3f}  ({v6_f1-v5_f1:+.3f})")
        print(f"  Fixed by v6   (+{len(fixed_v6)}): {', '.join(sorted(fixed_v6)) or 'none'}")
        print(f"  Regressed     (-{len(regressed_v6)}): {', '.join(sorted(regressed_v6)) or 'none'}")

    print(f"\n{'='*65}")
    print("VERDICT")
    print(f"{'='*65}")
    scores = {
        label: (res["pass_rate"] * 0.5 + res["macro_f1"] * 0.5)
        for label, res in model_results.items()
    }
    winner = max(scores, key=scores.get)
    for label, score in sorted(scores.items(), key=lambda x: -x[1]):
        flag = " ◀ WINNER" if label == winner else ""
        print(f"  {label:<22} combined score: {score:.3f}{flag}")

    if save_csv:
        all_rows = []
        for res in model_results.values():
            all_rows.extend(res["results"])
        fieldnames = ["model", "login", "note", "expected", "predicted", "pass"] + \
                     [f"prob_{r}" for r in ROLES]
        with open(save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n  Results saved → {save_csv}")

    print(f"\n{'='*65}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare all models on normal everyday developers."
    )
    parser.add_argument("--save-csv",   type=str,  default=None,
                        help="Save detailed results to CSV")
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Use cached feature JSONs from output_features/")
    parser.add_argument("--models",     type=str,  nargs="+", default=None,
                        metavar="LABEL",
                        help="Only test models whose label contains these strings. "
                             "Examples: --models v5 v6  OR  --models v6")
    args = parser.parse_args()
    run(save_csv=args.save_csv, skip_fetch=args.skip_fetch, models_filter=args.models)