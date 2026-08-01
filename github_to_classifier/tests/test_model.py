"""
test_model.py
-------------
Comprehensive test of the trained model against known developer profiles.

Covers two groups:
  Group A — Original profiles tested before retraining
  Group B — Individual library/tooling/native-mobile authors (personal accounts only)

NOTE: GitHub org accounts (gin-gonic, tokio-rs, actix, ReactiveX, airbnb,
      square etc.) have been replaced with the individual maintainers behind
      those projects. The pipeline is designed for personal profiles — org
      accounts have no bio, different repo structures, and skew results.

For each developer:
  - Fetches GitHub profile + top repos (uses same pipeline as main.py)
  - Runs classifier
  - Compares predicted roles against expected ground truth
  - Prints pass/fail with probability breakdown

Pass condition: all expected roles must appear in predicted roles.
  Extra predicted roles beyond expected are allowed (multi-label is fine).
  expected=[] means the developer should predict nothing (out-of-scope).

Usage
-----
    python test_model.py
    python test_model.py --model models/technical_roles_model_v2.pkl
    python test_model.py --save-csv test_results.csv
    python test_model.py --skip-fetch   # use cached feature JSONs only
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
from config import MODEL_PATH, VOCAB_PATH, TOP_REPOS
from github_client import select_top_repos

# ── Ground truth ──────────────────────────────────────────────────────────────
# Format: "login": {"expected": [roles], "group": "A|B", "note": "..."}
#
# expected = roles the model MUST predict for PASS
# expected = [] means nothing should be predicted (out-of-scope systems author)
# Extra predictions beyond expected do not cause failure

GROUND_TRUTH = {

    # ── Group A: Backend ──────────────────────────────────────────────────────
    "pydanny":        {"expected": ["Backend"],              "group": "A", "note": "Django author, Python"},
    "defunkt":        {"expected": ["Backend"],              "group": "A", "note": "Ruby, GitHub co-founder"},
    "tiangolo":       {"expected": ["Backend"],              "group": "A", "note": "FastAPI author"},
    "kennethreitz":   {"expected": ["Backend"],              "group": "A", "note": "requests, httpbin — sparse deps"},
    "mitsuhiko":      {"expected": ["Backend"],              "group": "A", "note": "Flask author — sparse deps"},
    "tenderlove":     {"expected": ["Backend"],              "group": "A", "note": "Rails core, Ruby — library author"},
    "dhh":            {"expected": ["Backend"],              "group": "A", "note": "Rails creator"},

    # ── Group A: Frontend ─────────────────────────────────────────────────────
    "gaearon":        {"expected": ["Frontend"],             "group": "A", "note": "React core (Dan Abramov)"},
    "yyx990803":      {"expected": ["Frontend"],             "group": "A", "note": "Vue.js author (Evan You)"},
    "LeaVerou":       {"expected": ["Frontend"],             "group": "A", "note": "CSS expert"},
    "paulirish":      {"expected": ["Frontend"],             "group": "A", "note": "Chrome DevTools, JS"},
    "addyosmani":     {"expected": ["Frontend"],             "group": "A", "note": "Google, web performance"},
    "kentcdodds":     {"expected": ["Frontend"],             "group": "A", "note": "React testing"},
    "Rich-Harris":    {"expected": ["Frontend"],             "group": "A", "note": "Svelte author"},
    "sindresorhus":   {"expected": ["Frontend"],             "group": "A", "note": "npm tooling author — sparse deps"},
    "tj":             {"expected": ["Frontend"],             "group": "A", "note": "Express, node CLI tools"},

    # ── Group A: Mobile ───────────────────────────────────────────────────────
    "nicklockwood":   {"expected": ["Mobile"],               "group": "A", "note": "iOS library author, Obj-C"},
    "JakeWharton":    {"expected": ["Mobile"],               "group": "A", "note": "Android/Kotlin library author"},
    "chrisbanes":     {"expected": ["Mobile"],               "group": "A", "note": "Android libs (PhotoView etc.)"},
    "pedrovgs":       {"expected": ["Mobile"],               "group": "A", "note": "Android libs"},

    # ── Group A: DevOps ───────────────────────────────────────────────────────
    "kelseyhightower":{"expected": ["DevOps"],               "group": "A", "note": "Kubernetes, GCP"},
    "mitchellh":      {"expected": ["DevOps"],               "group": "A", "note": "HashiCorp (Terraform, Vagrant)"},
    "jessfraz":       {"expected": ["DevOps"],               "group": "A", "note": "Containers, Docker"},
    "brikis98":       {"expected": ["DevOps"],               "group": "A", "note": "Terraform modules author"},
    "spf13":          {"expected": ["DevOps"],               "group": "A", "note": "Go CLI tools (Hugo, Cobra)"},

    # ── Group A: DataScientist ────────────────────────────────────────────────
    "fchollet":       {"expected": ["DataScientist"],        "group": "A", "note": "Keras author"},
    "karpathy":       {"expected": ["DataScientist"],        "group": "A", "note": "Tesla AI, deep learning"},
    "jakevdp":        {"expected": ["DataScientist"],        "group": "A", "note": "Jake VanderPlas, Python DS"},
    "rasbt":          {"expected": ["DataScientist"],        "group": "A", "note": "ML book author"},

    # ── Group A: Multi-label ──────────────────────────────────────────────────
    "wycats":         {"expected": ["Backend", "Frontend"],  "group": "A", "note": "Ember, Bundler — full-stack"},

    # ── Group A: Out-of-scope (should predict nothing) ────────────────────────
    "torvalds":       {"expected": [],                       "group": "A", "note": "Linux — systems, not web dev"},
    "gvanrossum":     {"expected": [],                       "group": "A", "note": "Python language author"},
    "antirez":        {"expected": [],                       "group": "A", "note": "Redis — C systems"},
    "bradfitz":       {"expected": [],                       "group": "A", "note": "Go stdlib — systems"},

    # ── Group B: Backend library authors (personal accounts) ──────────────────
    "carllerche":     {"expected": ["Backend"],              "group": "B", "note": "Tokio async runtime author, Rust"},
    "dtolnay":        {"expected": ["Backend"],              "group": "B", "note": "Rust library ecosystem (serde, syn)"},
    "mattn":          {"expected": ["Backend"],              "group": "B", "note": "Go OSS author, 200+ repos"},
    "miekg":          {"expected": ["Backend"],              "group": "B", "note": "Go DNS library author"},
    "cowtowncoder":   {"expected": ["Backend"],              "group": "B", "note": "Jackson JSON, Java"},
    "brettwooldridge": {"expected": ["Backend"],             "group": "B", "note": "HikariCP connection pool, Java"},
    "yuin":           {"expected": ["Backend"],              "group": "B", "note": "gopher-lua, Go scripting"},
    "plataformatec":  {"expected": ["Backend"],              "group": "B", "note": "Devise, Elixir — Rails/Phoenix"},

    # ── Group B: Frontend tooling authors (personal accounts) ─────────────────
    "isaacs":         {"expected": ["Frontend"],             "group": "B", "note": "npm creator, node core"},
    "substack":       {"expected": ["Frontend"],             "group": "B", "note": "browserify, node streams"},
    "feross":         {"expected": ["Frontend"],             "group": "B", "note": "WebTorrent, npm packages"},
    "nicolo-ribaudo": {"expected": ["Frontend"],             "group": "B", "note": "Babel core contributor"},
    "evanw":          {"expected": ["Frontend"],             "group": "B", "note": "esbuild author"},
    "sokra":          {"expected": ["Frontend"],             "group": "B", "note": "webpack author (Tobias Koppers)"},
    "lydell":         {"expected": ["Frontend"],             "group": "B", "note": "js-tokens, eslint-config author"},

    # ── Group B: Native mobile library authors (personal accounts) ────────────
    "orta":           {"expected": ["Mobile"],               "group": "B", "note": "CocoaPods, iOS tooling"},
    "supermarin":     {"expected": ["Mobile"],               "group": "B", "note": "XCTest, iOS testing libs"},
    "kean":           {"expected": ["Mobile"],               "group": "B", "note": "Nuke iOS image lib, Swift"},
    "realm":          {"expected": ["Mobile"],               "group": "B", "note": "Realm mobile database"},
    "onevcat":        {"expected": ["Mobile"],               "group": "B", "note": "Kingfisher iOS image lib, Swift"},
    "ashleymills":    {"expected": ["Mobile"],               "group": "B", "note": "iOS crypto library, Obj-C"},
}

ROLES = ["Backend", "Frontend", "Mobile", "DevOps", "DataScientist"]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_vocab(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        sys.exit(f"\n[ERROR] Vocab file not found: {path}\n")


def _extract_features(login: str, vocab: dict, feat_cols: list) -> dict | None:
    """Fetch GitHub data and build feature vector for one developer."""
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
    """Load pre-extracted feature JSON from output_features/ if available."""
    path = os.path.join("output_features", f"{login}_features.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        raw = json.load(f)
    return {col: float(raw.get(col, 0)) for col in feat_cols}


# ── Test runner ───────────────────────────────────────────────────────────────

def run_tests(model_path: str, save_csv: str | None, skip_fetch: bool) -> None:

    print(f"\nLoading model: {model_path}")
    model_bundle = clf_module.load_model(model_path)
    feat_cols    = model_bundle["feature_cols"]
    thresholds   = model_bundle["thresholds"]

    # Show effective thresholds after classifier.py overrides
    test_probs  = {r: 0.0 for r in ROLES}
    _, _        = clf_module.classify({}, model_bundle)  # warm up
    print(f"  Feature columns        : {len(feat_cols)}")
    print(f"  Calibrated thresholds  : {thresholds}")

    vocab = _load_vocab(VOCAB_PATH)

    results     = []
    role_tp     = defaultdict(int)
    role_fp     = defaultdict(int)
    role_fn     = defaultdict(int)
    group_pass  = defaultdict(int)
    group_total = defaultdict(int)

    total   = len(GROUND_TRUTH)
    done    = 0
    passed  = 0
    failed  = 0
    errored = 0

    print(f"\n{'=' * 72}")
    print(f"Running tests: {total} developers")
    print(f"{'=' * 72}\n")

    for login, meta in GROUND_TRUTH.items():
        done += 1
        expected = set(meta["expected"])
        group    = meta["group"]
        note     = meta["note"]

        print(f"[{done:>2}/{total}] @{login:<24} ({group}) {note[:38]}")

        # ── Feature extraction ────────────────────────────────────
        features = None

        if skip_fetch:
            features = _load_cached_features(login, feat_cols)
            if features is None:
                print(f"         ⚠  No cached features — skipping\n")
                errored += 1
                group_total[group] += 1
                continue
        else:
            try:
                features = _extract_features(login, vocab, feat_cols)
            except Exception as e:
                print(f"         ✗  ERROR fetching: {e}\n")
                errored += 1
                group_total[group] += 1
                continue

            if features is None:
                print(f"         ✗  No repos found\n")
                errored += 1
                group_total[group] += 1
                continue

        # ── Classify ──────────────────────────────────────────────
        try:
            predicted_list, probs = clf_module.classify(features, model_bundle)
        except Exception as e:
            print(f"         ✗  ERROR classifying: {e}\n")
            errored += 1
            group_total[group] += 1
            continue

        predicted = set(predicted_list)

        # ── Pass/Fail ─────────────────────────────────────────────
        if expected:
            missing = expected - predicted
            is_pass = len(missing) == 0
        else:
            # Out-of-scope: pass if nothing predicted
            missing = set()
            is_pass = len(predicted) == 0

        status = "✓ PASS" if is_pass else "✗ FAIL"

        if is_pass:
            passed += 1
            group_pass[group] += 1
        else:
            failed += 1

        group_total[group] += 1

        # ── Per-role TP/FP/FN ─────────────────────────────────────
        for role in ROLES:
            in_expected  = role in expected
            in_predicted = role in predicted
            if in_expected and in_predicted:
                role_tp[role] += 1
            elif not in_expected and in_predicted:
                role_fp[role] += 1
            elif in_expected and not in_predicted:
                role_fn[role] += 1

        # ── Print result ──────────────────────────────────────────
        prob_str = "  ".join(
            f"{r[:2]}={probs.get(r, 0):.2f}{'*' if r in predicted else ''}"
            for r in ROLES
        )
        print(f"         {status}")
        print(f"         Expected : {sorted(expected) or '(none)'}")
        print(f"         Predicted: {sorted(predicted) or '(none)'}")
        print(f"         Probs    : {prob_str}")
        if not is_pass:
            if expected:
                print(f"         Missing  : {sorted(missing)}")
            else:
                print(f"         Spurious : {sorted(predicted)}")
        print()

        results.append({
            "login":     login,
            "group":     group,
            "note":      note,
            "expected":  "|".join(sorted(expected)),
            "predicted": "|".join(sorted(predicted)),
            "pass":      "PASS" if is_pass else "FAIL",
            **{f"prob_{r}": round(probs.get(r, 0), 4) for r in ROLES},
        })

        if not skip_fetch:
            time.sleep(1)

    # ── Per-role metrics ──────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("PER-ROLE METRICS  (excludes out-of-scope developers)")
    print(f"{'=' * 72}")
    print(f"  {'Role':<16} {'TP':>4} {'FP':>4} {'FN':>4} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(f"  {'-' * 60}")

    for role in ROLES:
        tp = role_tp[role]
        fp = role_fp[role]
        fn = role_fn[role]
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        flag = "  ◀ needs work" if f1 < 0.70 else ""
        print(f"  {role:<16} {tp:>4} {fp:>4} {fn:>4} {p:>10.3f} {r:>8.3f} {f1:>8.3f}{flag}")

    # ── Group summary ─────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("SUMMARY")
    print(f"{'=' * 72}")
    print(f"  Total developers : {total}")
    print(f"  Passed           : {passed}  ({passed/total*100:.1f}%)")
    print(f"  Failed           : {failed}  ({failed/total*100:.1f}%)")
    print(f"  Errors           : {errored}")
    print()
    print(f"  {'Grp':<5} {'Description':<26} {'Pass':>5} {'Total':>6} {'Rate':>8}")
    print(f"  {'-' * 50}")
    for g in sorted(group_total.keys()):
        t    = group_total[g]
        p    = group_pass[g]
        rate = p / t * 100 if t > 0 else 0
        desc = "Original profiles" if g == "A" else "New library/tooling authors"
        print(f"  {g:<5} {desc:<26} {p:>5} / {t:<5}  {rate:>5.1f}%")

    # ── Failures list ─────────────────────────────────────────────
    failures = [r for r in results if r["pass"] == "FAIL"]
    if failures:
        print(f"\n{'=' * 72}")
        print(f"FAILURES ({len(failures)})")
        print(f"{'=' * 72}")
        for r in failures:
            exp  = r["expected"]  or "(none)"
            pred = r["predicted"] or "(none)"
            print(f"  @{r['login']:<24} ({r['group']})  expected={exp:<30} predicted={pred}")

    # ── Save CSV ──────────────────────────────────────────────────
    if save_csv:
        fieldnames = [
            "login", "group", "note", "expected", "predicted", "pass",
        ] + [f"prob_{r}" for r in ROLES]
        with open(save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\n  Results saved → {save_csv}")

    print(f"\n{'=' * 72}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test the trained model against known developer profiles."
    )
    parser.add_argument(
        "--model", type=str, default=MODEL_PATH,
        help=f"Model path (default: {MODEL_PATH})"
    )
    parser.add_argument(
        "--save-csv", type=str, default=None,
        help="Save detailed results to a CSV file"
    )
    parser.add_argument(
        "--skip-fetch", action="store_true",
        help="Use cached feature JSONs from output_features/ instead of fetching live"
    )
    args = parser.parse_args()

    run_tests(
        model_path=args.model,
        save_csv=args.save_csv,
        skip_fetch=args.skip_fetch,
    )