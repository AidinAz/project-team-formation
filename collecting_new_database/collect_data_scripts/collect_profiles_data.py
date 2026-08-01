

import os
import re
import csv
import json
import time
import base64
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# ── Config ────────────────────────────────────────────────────────────────────

GITHUB_TOKEN  = os.environ.get("GITHUB_TOKEN",  "")
MAX_REPOS_TO_CHECK = 20   # repos inspected per user
MAX_WORKERS        = 5    # concurrent threads for Phase 2
MIN_SCORE_DEFAULT  = 6    # default minimum DS score to keep a user

_SESSION = requests.Session()
_SESSION.headers.update({
    "Accept": "application/vnd.github.v3+json",
    **({"Authorization": f"Bearer {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}),
})

# ── DS signal definitions ─────────────────────────────────────────────────────

DS_LANGUAGES = {"Python", "R", "Julia", "Jupyter Notebook"}

DS_TOPICS = {
    "machine-learning", "deep-learning", "data-science", "neural-network",
    "nlp", "natural-language-processing", "computer-vision",
    "reinforcement-learning", "pytorch", "tensorflow", "scikit-learn",
    "pandas", "numpy", "keras", "data-analysis", "statistics", "ml",
    "artificial-intelligence", "ai", "time-series", "data-visualization",
    "feature-engineering", "classification", "regression", "clustering",
    "xgboost", "lightgbm", "jupyter", "kaggle", "transformers", "llm",
    "generative-ai",
}

DS_DEPS = {
    "tensorflow", "keras", "torch", "pytorch", "scikit-learn", "sklearn",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    "jupyter", "notebook", "ipython", "ipykernel",
    "xgboost", "lightgbm", "catboost", "statsmodels", "nltk", "spacy",
    "transformers", "datasets", "huggingface-hub", "openai",
    "opencv-python", "cv2", "pillow", "albumentations",
    "sqlalchemy", "pymongo", "pyspark", "dask", "polars",
    "mlflow", "wandb", "optuna",
}

DS_KEYWORDS = {
    "machine-learning", "machinelearning", "deep-learning", "deeplearning",
    "neural", "classifier", "classification", "regression", "clustering",
    "sentiment", "nlp", "computer-vision", "image-recognition",
    "data-analysis", "data-science", "datascience", "prediction",
    "recommendation", "anomaly", "forecast", "kaggle", "notebook",
    "pytorch", "tensorflow", "sklearn", "pandas", "numpy",
    "reinforcement", "generative", "transformer", "bert", "gpt", "llm",
}

SCORE_WEIGHTS = {
    "has_ds_language": 1,
    "has_ds_topics":   2,
    "has_ds_deps":     3,
    "has_notebooks":   2,
    "has_ds_keywords": 1,
}

# ── Search queries ────────────────────────────────────────────────────────────

SEARCH_QUERIES = [
    'type:user "data scientist" in:bio followers:>30',
    'type:user "machine learning" in:bio followers:>30',
    'type:user "deep learning" in:bio followers:>30',
    'type:user "data science" in:bio followers:>30',
    'type:user "ml engineer" in:bio followers:>20',
    'type:user "ai researcher" in:bio followers:>20',
    'type:user "nlp" in:bio language:python followers:>20',
    'type:user "computer vision" in:bio followers:>20',
    'type:user language:python "neural" in:bio followers:>30',
    'type:user language:r "statistics" in:bio followers:>20',
    'type:user "kaggle" in:bio followers:>20',
    'type:user "pytorch" in:bio followers:>20',
    'type:user "tensorflow" in:bio followers:>20',
]


# ── GitHub API helpers ────────────────────────────────────────────────────────

def gh_get(url: str, params: dict = None):
    """Authenticated GET with automatic rate-limit back-off."""
    while True:
        try:
            resp = _SESSION.get(url, params=params, timeout=30)
        except requests.RequestException as e:
            print(f"  [network error] {e}", flush=True)
            time.sleep(5)
            continue

        if resp.status_code in (403, 429):
            reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 61))
            wait  = max(reset - int(time.time()), 1) + 2
            print(f"  [rate limit] sleeping {wait}s …", flush=True)
            time.sleep(wait)
            continue

        if resp.status_code in (404, 409, 451):
            return None
        if resp.status_code >= 500:
            time.sleep(10)
            continue

        try:
            resp.raise_for_status()
            return resp.json()
        except Exception:
            return None


def gh_search_users(query: str, max_results: int = 200) -> list:
    """Run one search query, return up to max_results user dicts."""
    users    = []
    per_page = 100

    for page in range(1, 11):
        data = gh_get(
            "https://api.github.com/search/users",
            {"q": query, "per_page": per_page, "page": page, "sort": "followers"},
        )
        if not data or "items" not in data:
            break
        users.extend(data["items"])
        if len(data["items"]) < per_page or len(users) >= max_results:
            break
        time.sleep(2)

    return users[:max_results]


# ── Per-user verification helpers ────────────────────────────────────────────

def _fetch_user_repos(login: str) -> list:
    repos = gh_get(
        f"https://api.github.com/users/{login}/repos",
        {"type": "owner", "sort": "pushed", "per_page": MAX_REPOS_TO_CHECK},
    )
    if not repos or not isinstance(repos, list):
        return []
    return [r for r in repos if not r.get("fork", False)][:MAX_REPOS_TO_CHECK]


def _fetch_requirements(login: str, repo_name: str) -> set:
    """Parse requirements.txt from a repo and return lowercase dep names."""
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/contents/requirements.txt"
    )
    if not data or "content" not in data:
        return set()
    try:
        raw  = base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        deps = set()
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "-", "git+")):
                continue
            name = re.split(r"[><=!;\[# ]", line)[0].strip().lower()
            if name:
                deps.add(name)
        return deps
    except Exception:
        return set()


def _has_notebooks(login: str, repo_name: str, branch: str) -> bool:
    """Return True if the repo contains any .ipynb files."""
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/git/trees/{branch}",
        {"recursive": "1"},
    )
    if not data:
        return False
    return any(
        f.get("path", "").endswith(".ipynb")
        for f in data.get("tree", [])
        if f.get("type") == "blob"
    )


# ── Core verification ─────────────────────────────────────────────────────────

def verify_user(login: str, followers: int, public_repos: int) -> dict | None:
    """
    Inspect the user's repos and return a scored profile dict.
    Returns None if the user has no accessible repos.
    """
    repos = _fetch_user_repos(login)
    if not repos:
        return None

    all_languages    = Counter()
    matched_topics   = set()
    matched_deps     = set()
    notebooks_found  = False
    matched_keywords = set()

    for repo in repos:
        repo_name = repo.get("name", "")
        desc      = (repo.get("description") or "").lower()
        topics    = [t.lower() for t in (repo.get("topics") or [])]
        lang      = repo.get("language") or ""
        branch    = repo.get("default_branch", "main")

        # Signal 1: language
        if lang:
            all_languages[lang] += 1

        # Signal 2: topics — check against DS topic set
        for t in topics:
            if t in DS_TOPICS:
                matched_topics.add(t)

        # Signal 3: dependencies — only fetch for Python repos to save API calls
        if lang == "Python":
            deps = _fetch_requirements(login, repo_name)
            matched_deps |= {d for d in deps if d in DS_DEPS}

        # Signal 4: Jupyter notebooks — stop as soon as we find one
        if not notebooks_found and lang in ("Python", "Jupyter Notebook"):
            notebooks_found = _has_notebooks(login, repo_name, branch)

        # Signal 5: repo name + description keywords
        name_tokens = repo_name.lower().replace("-", " ").replace("_", " ")
        combined    = name_tokens + " " + desc
        matched_keywords |= {kw for kw in DS_KEYWORDS if kw in combined}

    # ── Score ─────────────────────────────────────────────────────
    ds_languages = {l for l in all_languages if l in DS_LANGUAGES}

    signals = {
        "has_ds_language": 1 if ds_languages    else 0,
        "has_ds_topics":   1 if matched_topics   else 0,
        "has_ds_deps":     1 if matched_deps     else 0,
        "has_notebooks":   1 if notebooks_found  else 0,
        "has_ds_keywords": 1 if matched_keywords else 0,
    }

    ds_score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":           login,
        "profile_url":     f"https://github.com/{login}",
        "followers":       followers,
        "public_repos":    public_repos,
        "ds_score":        ds_score,
        "has_ds_language": signals["has_ds_language"],
        "has_ds_topics":   signals["has_ds_topics"],
        "has_ds_deps":     signals["has_ds_deps"],
        "has_notebooks":   signals["has_notebooks"],
        "has_ds_keywords": signals["has_ds_keywords"],
        "top_languages":   ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":  ", ".join(sorted(matched_topics)),
        "matched_deps":    ", ".join(sorted(matched_deps)),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def collect(limit: int, output: str, min_score: int) -> None:

    # ── Phase 1: candidate discovery ──────────────────────────────
    print("=" * 60)
    print("Phase 1: Searching for candidates …")
    print("=" * 60)

    candidates = {}   # login → basic info dict

    for query in SEARCH_QUERIES:
        if len(candidates) >= limit * 3:   # 3× buffer to allow for filtering drop-off
            break

        print(f"\nQuery: {query}")
        users = gh_search_users(query, max_results=200)

        added = 0
        for u in users:
            login = u.get("login", "")
            if not login or login in candidates:
                continue
            candidates[login] = {
                "login":        login,
                "followers":    u.get("followers", 0),
                "public_repos": u.get("public_repos", 0),
            }
            added += 1

        print(f"  → {added} new candidates (pool: {len(candidates)})")
        time.sleep(3)

    print(f"\nTotal candidates to verify: {len(candidates)}")

    # ── Phase 2: repo-level verification ──────────────────────────
    print("\n" + "=" * 60)
    print(f"Phase 2: Verifying candidates (min score needed: {min_score} / {sum(SCORE_WEIGHTS.values())}) …")
    print("=" * 60 + "\n")

    verified  = []
    processed = 0
    total     = len(candidates)

    def _worker(c):
        return verify_user(c["login"], c["followers"], c["public_repos"])

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(_worker, c): c["login"]
            for c in candidates.values()
        }

        for future in as_completed(futures):
            login = futures[future]
            processed += 1

            try:
                result = future.result()
            except Exception as e:
                print(f"  [{processed}/{total}] {login} — ERROR: {e}", flush=True)
                continue

            if result is None:
                print(f"  [{processed}/{total}] {login} — no repos, skipped", flush=True)
                continue

            score = result["ds_score"]
            if score >= min_score:
                verified.append(result)
                signals_str = "  ".join(
                    k.replace("has_", "") for k, v in {
                        "has_ds_language": result["has_ds_language"],
                        "has_ds_topics":   result["has_ds_topics"],
                        "has_ds_deps":     result["has_ds_deps"],
                        "has_notebooks":   result["has_notebooks"],
                        "has_ds_keywords": result["has_ds_keywords"],
                    }.items() if v
                )
                print(
                    f"  [{processed}/{total}] ✓ {login:<25} score={score}  [{signals_str}]",
                    flush=True,
                )
            else:
                print(
                    f"  [{processed}/{total}] ✗ {login:<25} score={score}",
                    flush=True,
                )

            if len(verified) >= limit:
                for f in futures:
                    f.cancel()
                break

    # Sort by score descending
    verified.sort(key=lambda x: x["ds_score"], reverse=True)
    verified = verified[:limit]

    # ── Write CSV ─────────────────────────────────────────────────
    fieldnames = [
        "login", "profile_url", "followers", "public_repos",
        "ds_score",
        "has_ds_language", "has_ds_topics", "has_ds_deps",
        "has_notebooks",   "has_ds_keywords",
        "top_languages",   "matched_topics", "matched_deps",
    ]

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(verified)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Done. {len(verified)} verified DS profiles saved → {output}")
    print(f"\nScore distribution (higher = more confident DS):")
    score_dist = Counter(r["ds_score"] for r in verified)
    for score in sorted(score_dist, reverse=True):
        bar = "█" * score_dist[score]
        print(f"  score {score}: {score_dist[score]:>4} users  {bar}")
    print(f"\nMax possible score : {sum(SCORE_WEIGHTS.values())}")
    print(f"Score weights      : {SCORE_WEIGHTS}")
    print("=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect verified Data Scientist GitHub profiles."
    )
    parser.add_argument(
        "--limit", type=int, default=500,
        help="Number of verified profiles to collect (default: 500)"
    )
    parser.add_argument(
        "--output", type=str, default="ds_profiles.csv",
        help="Output CSV filename (default: ds_profiles.csv)"
    )
    parser.add_argument(
        "--min-score", type=int, default=MIN_SCORE_DEFAULT,
        help=(
            f"Minimum DS score to keep a profile (default: {MIN_SCORE_DEFAULT}). "
            f"Max possible = {sum(SCORE_WEIGHTS.values())}. "
            "Raise this for stricter filtering."
        )
    )
    args = parser.parse_args()

    collect(limit=args.limit, output=args.output, min_score=args.min_score)