"""
main.py
-------
CLI entry point and top-level pipeline for github_to_classifier.

Usage
-----
    # Classify a full profile:
    python main.py https://github.com/torvalds

    # Classify with a CV:
    python main.py https://github.com/torvalds --cv path/to/cv.pdf

    # Classify from CV only (no GitHub):
    python main.py --cv-only path/to/cv.pdf

    # Classify a single repo:
    python main.py https://github.com/torvalds/linux

    # Save feature JSON (includes domain_scores):
    python main.py https://github.com/torvalds --save-json


Environment variables
---------------------
    GITHUB_TOKEN   GitHub personal access token (strongly recommended — 5000 req/hr vs 60)
"""

import os
import sys
import json
import argparse
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")

import github_client
import feature_builder
import cv_parser
import classifier as clf_module
import formatter
from config import (GITHUB_TOKEN, MAX_REPOS, TOP_REPOS, MODEL_PATH, MODEL_FS_PATH, VOCAB_PATH)



def _parse_target(url: str) -> tuple[str, str | None]:

    target = url.strip()
    if "github.com" in target:
        target = target.split("github.com/")[-1].rstrip("/")
    if "/" in target:
        owner, repo = target.split("/", 1)
        return owner, repo
    return target, None


def _load_vocab(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        sys.exit(f"\n[ERROR] Vocab file '{path}' not found.\n")


def _save_features_json(features: dict, owner: str) -> None:

    clean = {}
    for k, v in features.items():
        if k == "domain_scores":
            if v:  # nested dict — write directly
                clean[k] = v
            continue
        if isinstance(v, (bool, np.bool_)):
            v = bool(v)
        if v and v != 0:
            clean[k] = v
    output_dir = "output_features"
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"{owner.replace('/', '_')}_features.json")
    with open(fname, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"  Feature JSON saved → {fname}", flush=True)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(
    target_url: str | None = None,
    fullstack: bool = False,
    save_json: bool = False,
    cv_path: str | None = None,
    cv_only: bool = False,
) -> tuple[list[str], dict[str, float], dict]:

    # ── CV-only mode: skip all GitHub fetching ────────────────────
    if cv_only:
        if not cv_path:
            sys.exit("\n[ERROR] --cv-only requires --cv <path>.\n")

        model_path   = MODEL_FS_PATH if fullstack else MODEL_PATH
        model_bundle = clf_module.load_model(model_path)
        vocab        = _load_vocab(VOCAB_PATH)
        feat_cols    = model_bundle["feature_cols"]

        print(f"\nCV-only mode — skipping GitHub entirely.", flush=True)
        print(f"Parsing CV: {cv_path}", flush=True)
        features = cv_parser.extract_cv_features(cv_path, vocab, feat_cols)
        cv_non_zero = sum(1 for k, v in features.items() if k != "domain_scores" and v and v != 0)
        print(f"  CV: {cv_non_zero} non-zero features out of {len(features)}", flush=True)

        agg: dict = {
            "bio":          "",
            "all_descs":    "",
            "all_topics":   "",
            "all_names":    "",
            "all_readmes":  "",
            "all_commits":  "",
            "lang_bytes":   Counter(),
            "lang_files":   Counter(),
            "lang_commits": Counter(),
            "dependencies": set(),
            "total_repos":  0,
        }
        label = os.path.splitext(os.path.basename(cv_path))[0]

        if save_json:
            _save_features_json(features, label)

        predicted, probs = clf_module.classify(features, model_bundle)
        formatter.print_results(label, predicted, probs, agg)
        return predicted, probs, features

    # ── Normal mode ───────────────────────────────────────────────
    if not target_url:
        sys.exit("\n[ERROR] A GitHub URL is required unless --cv-only is set.\n")

    owner, repo_name = _parse_target(target_url)
    is_single_repo   = repo_name is not None

    if not GITHUB_TOKEN:
        print("[warn] No GITHUB_TOKEN set — rate limit is 60 req/hr. Set GITHUB_TOKEN for 5000/hr.")

    # ── Load model & vocab ────────────────────────────────────────
    model_path   = MODEL_FS_PATH if fullstack else MODEL_PATH
    model_bundle = clf_module.load_model(model_path)
    vocab        = _load_vocab(VOCAB_PATH)
    feat_cols    = model_bundle["feature_cols"]

    # ── Fetch GitHub repos ────────────────────────────────────────
    print(f"\nFetching GitHub data for: {target_url}", flush=True)
    profile_info = github_client.gh_get(f"https://api.github.com/users/{owner}") or {}
    bio = profile_info.get("bio") or ""
    print(f"  Bio: {bio[:80] or '(none)'}", flush=True)

    if is_single_repo:
        repo_info = github_client.gh_get(f"https://api.github.com/repos/{owner}/{repo_name}")
        if not repo_info:
            sys.exit(f"ERROR: Repo {owner}/{repo_name} not found.")
        topics_data = github_client.gh_get(
            f"https://api.github.com/repos/{owner}/{repo_name}/topics"
        ) or {}
        repo_info["topics"] = topics_data.get("names", [])
        repos_to_process = [repo_info]
    else:
        all_repos = github_client.gh_paginate(
            f"https://api.github.com/users/{owner}/repos",
            {"type": "owner", "sort": "pushed"},
        )
        repos_to_process = github_client.select_top_repos(all_repos, top_n=TOP_REPOS)

    print(f"  Processing {len(repos_to_process)} repo(s) concurrently …", flush=True)

    # ── Fetch all repos in parallel ───────────────────────────────
    all_repo_data = github_client.collect_all_repos(owner, repos_to_process)

    # ── Aggregate signals across repos ────────────────────────────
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
        # ── Popularity weight ─────────────────────────────────────
        stars  = data.get("stars", 0)
        forks  = data.get("forks", 0)
        weight = feature_builder._popularity_weight(stars, forks)
        if stars > 0:
            print(f"    ★ {data['name']} — {stars} stars → weight {weight:.2f}×", flush=True)

        # ── Text: repeat high-star repo text proportionally ───────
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

    print("\nBuilding feature vector …", flush=True)
    github_features = feature_builder.build_feature_vector(agg, vocab, feat_cols)
    gh_non_zero = sum(1 for k, v in github_features.items() if k != "domain_scores" and v and v != 0)
    print(f"  GitHub: {gh_non_zero} non-zero features out of {len(feat_cols)}", flush=True)

    domain_scores = github_features.get("domain_scores", {})
    if domain_scores:
        top_domains = sorted(domain_scores.items(), key=lambda x: -x[1])[:5]
        domain_str  = "  ".join(f"{d}={s:.2f}" for d, s in top_domains)
        print(f"  Domains detected: {domain_str}", flush=True)

    if cv_path:
        print(f"\nParsing CV: {cv_path}", flush=True)
        cv_features  = cv_parser.extract_cv_features(cv_path, vocab, feat_cols)
        features     = feature_builder.merge_features(github_features, cv_features)
        merged_non_zero = sum(1 for k, v in features.items() if k != "domain_scores" and v and v != 0)
        print(f"  Merged: {merged_non_zero} non-zero features after combining GitHub + CV", flush=True)
    else:
        features = github_features

    if save_json:
        _save_features_json(features, owner)

    # ── Classify & display ────────────────────────────────────────
    predicted, probs = clf_module.classify(features, model_bundle)
    formatter.print_results(owner, predicted, probs, agg)

    return predicted, probs, features



def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Classify a GitHub developer's technical roles using the trained model."
    )
    p.add_argument("url",
        nargs="?",
        default=None,
        help="GitHub profile or repo URL  (e.g. https://github.com/torvalds). "
             "Not required when --cv-only is set.")
    p.add_argument("--cv",
        metavar="PATH",
        default=None,
        help="Path to a CV file (.pdf or .txt) to supplement GitHub signals")
    p.add_argument("--cv-only",
        action="store_true",
        help="Classify from CV alone — no GitHub data is fetched (requires --cv)")
    p.add_argument("--fullstack", action="store_true",
        help="Use the full-stack model (includes FullStack role)")
    p.add_argument("--save-json", action="store_true",
        help="Save extracted feature vector as JSON (includes domain_scores)")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    run(
        args.url,
        fullstack=args.fullstack,
        save_json=args.save_json,
        cv_path=args.cv,
        cv_only=args.cv_only,
    )