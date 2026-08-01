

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

GITHUB_TOKEN       = os.environ.get("GITHUB_TOKEN", "")
MAX_REPOS_TO_CHECK = 20
MAX_WORKERS        = 5
MIN_SCORE_DEFAULT  = 7

_SESSION = requests.Session()
_SESSION.headers.update({
    "Accept": "application/vnd.github.v3+json",
    **({"Authorization": f"Bearer {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}),
})

# ── Frontend signal definitions ───────────────────────────────────────────────

FRONTEND_LANGUAGES = {
    "JavaScript", "TypeScript", "CSS", "HTML", "Vue",
    "CoffeeScript", "Svelte",
}

FRONTEND_TOPICS = {
    "frontend", "frontend-development", "web-development",
    "react", "reactjs", "vue", "vuejs", "angular", "angularjs",
    "svelte", "nextjs", "next-js", "nuxtjs", "nuxt",
    "html", "css", "sass", "scss", "tailwindcss", "bootstrap",
    "webpack", "vite", "parcel", "babel",
    "javascript", "typescript",
    "ui", "ux", "ui-design", "component-library",
    "spa", "pwa", "web-app", "landing-page",
    "redux", "zustand", "graphql", "apollo",
}

FRONTEND_DEPS = {
    "react", "react-dom", "react-router", "react-router-dom",
    "redux", "react-redux", "@reduxjs/toolkit",
    "next", "gatsby", "react-query", "@tanstack/react-query",
    "styled-components", "emotion", "@emotion/react",
    "vue", "vue-router", "vuex", "pinia", "nuxt",
    "@vue/cli", "vite",
    "@angular/core", "@angular/cli", "@angular/router",
    "rxjs", "ngrx",
    "svelte", "@sveltejs/kit",
    "webpack", "vite", "parcel", "rollup", "esbuild",
    "babel", "@babel/core", "babel-loader",
    "tailwindcss", "bootstrap", "sass", "less",
    "postcss", "autoprefixer", "styled-components",
    "jest", "vitest", "cypress", "playwright",
    "@testing-library/react", "@testing-library/vue",
    "axios", "lodash", "moment", "dayjs",
    "formik", "react-hook-form", "zod", "yup",
}

FRONTEND_KEYWORDS = {
    "frontend", "ui", "ux", "component", "landing-page", "landingpage",
    "portfolio", "website", "web-app", "webapp", "spa",
    "react", "vue", "angular", "svelte", "nextjs",
    "css", "sass", "tailwind", "bootstrap",
    "dashboard", "admin-panel", "design-system",
    "animation", "responsive", "pwa",
}

FRONTEND_CONFIG_FILES = {
    "webpack.config.js", "webpack.config.ts",
    "vite.config.js", "vite.config.ts",
    ".babelrc", "babel.config.js", "babel.config.json",
    "tailwind.config.js", "tailwind.config.ts",
    "postcss.config.js", "postcss.config.ts",
    ".eslintrc.js", ".eslintrc.json", ".eslintrc.yml",
    "angular.json",
    "svelte.config.js",
    "next.config.js", "next.config.ts",
    "nuxt.config.js", "nuxt.config.ts",
}

SCORE_WEIGHTS = {
    "has_frontend_language": 1,
    "has_frontend_topics":   2,
    "has_frontend_deps":     3,
    "has_frontend_keywords": 2,
    "has_frontend_config":   2,
}

FIELDNAMES = [
    "login", "profile_url", "followers", "public_repos",
    "frontend_score",
    "has_frontend_language", "has_frontend_topics", "has_frontend_deps",
    "has_frontend_keywords", "has_frontend_config",
    "top_languages", "matched_topics", "matched_deps",
]

SEARCH_QUERIES = [
    'type:user "frontend developer" in:bio followers:>30',
    'type:user "frontend engineer" in:bio followers:>30',
    'type:user "react developer" in:bio followers:>20',
    'type:user "vue developer" in:bio followers:>20',
    'type:user "angular developer" in:bio followers:>20',
    'type:user "ui developer" in:bio followers:>20',
    'type:user "web developer" in:bio language:javascript followers:>50',
    'type:user language:javascript followers:>300',
    'type:user language:typescript followers:>200',
    'type:user "nextjs" in:bio followers:>20',
    'type:user "svelte" in:bio followers:>20',
    'type:user "css" in:bio language:javascript followers:>30',
    'type:user "tailwind" in:bio followers:>20',
    'type:user "react" in:bio language:typescript followers:>30',
    'type:user "javascript" in:bio followers:>100',
]

# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_progress(progress_file: str) -> set:
    """Return set of logins already processed in a previous run."""
    processed = set()
    if os.path.exists(progress_file):
        with open(progress_file, encoding="utf-8") as f:
            for line in f:
                login = line.strip()
                if login:
                    processed.add(login)
    return processed


def _save_progress(progress_file: str, login: str) -> None:
    """Append one login to the progress file immediately."""
    with open(progress_file, "a", encoding="utf-8") as f:
        f.write(login + "\n")


def _count_saved(output_file: str) -> int:
    """Count rows already in the output CSV."""
    if not os.path.exists(output_file):
        return 0
    with open(output_file, encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def _append_csv(output_file: str, row: dict) -> None:
    """Write one verified user to CSV immediately — no buffering."""
    write_header = not os.path.exists(output_file)
    with open(output_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ── GitHub API helpers ────────────────────────────────────────────────────────

def gh_get(url: str, params: dict = None):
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


# ── Per-user verification helpers ─────────────────────────────────────────────

def _fetch_user_repos(login: str) -> list:
    repos = gh_get(
        f"https://api.github.com/users/{login}/repos",
        {"type": "owner", "sort": "pushed", "per_page": MAX_REPOS_TO_CHECK},
    )
    if not repos or not isinstance(repos, list):
        return []
    return [r for r in repos if not r.get("fork", False)][:MAX_REPOS_TO_CHECK]


def _fetch_package_json_deps(login: str, repo_name: str) -> set:
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/contents/package.json"
    )
    if not data or "content" not in data:
        return set()
    try:
        raw = base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        obj = json.loads(raw)
        deps = set()
        for section in ("dependencies", "devDependencies", "peerDependencies"):
            deps.update(k.lower() for k in obj.get(section, {}).keys())
        return deps
    except Exception:
        return set()


def _check_frontend_config(login: str, repo_name: str, branch: str) -> bool:
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/git/trees/{branch}",
        {"recursive": "1"},
    )
    if not data:
        return False
    for f in data.get("tree", []):
        if f.get("type") == "blob" and os.path.basename(f.get("path", "")) in FRONTEND_CONFIG_FILES:
            return True
    return False


# ── Core verification ─────────────────────────────────────────────────────────

def verify_user(login: str, followers: int, public_repos: int) -> dict | None:
    repos = _fetch_user_repos(login)
    if not repos:
        return None

    all_languages    = Counter()
    matched_topics   = set()
    matched_deps     = set()
    config_found     = False
    matched_keywords = set()

    for repo in repos:
        repo_name = repo.get("name", "")
        desc      = (repo.get("description") or "").lower()
        topics    = [t.lower() for t in (repo.get("topics") or [])]
        lang      = repo.get("language") or ""
        branch    = repo.get("default_branch", "main")

        if lang:
            all_languages[lang] += 1
        for t in topics:
            if t in FRONTEND_TOPICS:
                matched_topics.add(t)
        if lang in ("JavaScript", "TypeScript", "Vue", "Svelte"):
            deps = _fetch_package_json_deps(login, repo_name)
            matched_deps |= {d for d in deps if d in FRONTEND_DEPS}
        name_tokens = repo_name.lower().replace("-", " ").replace("_", " ")
        combined    = name_tokens + " " + desc
        matched_keywords |= {kw for kw in FRONTEND_KEYWORDS if kw in combined}
        if not config_found and lang in FRONTEND_LANGUAGES:
            config_found = _check_frontend_config(login, repo_name, branch)

    frontend_langs = {l for l in all_languages if l in FRONTEND_LANGUAGES}

    signals = {
        "has_frontend_language": 1 if frontend_langs   else 0,
        "has_frontend_topics":   1 if matched_topics   else 0,
        "has_frontend_deps":     1 if matched_deps     else 0,
        "has_frontend_keywords": 1 if matched_keywords else 0,
        "has_frontend_config":   1 if config_found     else 0,
    }
    frontend_score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":                 login,
        "profile_url":           f"https://github.com/{login}",
        "followers":             followers,
        "public_repos":          public_repos,
        "frontend_score":        frontend_score,
        "has_frontend_language": signals["has_frontend_language"],
        "has_frontend_topics":   signals["has_frontend_topics"],
        "has_frontend_deps":     signals["has_frontend_deps"],
        "has_frontend_keywords": signals["has_frontend_keywords"],
        "has_frontend_config":   signals["has_frontend_config"],
        "top_languages":         ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":        ", ".join(sorted(matched_topics)),
        "matched_deps":          ", ".join(sorted(matched_deps)),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def collect(limit: int, output: str, min_score: int) -> None:
    progress_file = output.replace(".csv", "_progress.txt")

    # ── Load checkpoint state ─────────────────────────────────────
    already_done   = _load_progress(progress_file)
    verified_count = _count_saved(output)

    if already_done:
        print(f"Resuming: {verified_count} already saved, {len(already_done)} already processed.")
    else:
        print("Starting fresh run.")

    # ── Phase 1: candidate discovery ──────────────────────────────
    print("\n" + "=" * 60)
    print("Phase 1: Searching for candidates …")
    print("=" * 60)

    candidates = {}
    for query in SEARCH_QUERIES:
        if len(candidates) >= limit * 3:
            break
        print(f"\nQuery: {query}")
        users = gh_search_users(query, max_results=200)
        added = 0
        for u in users:
            login = u.get("login", "")
            if not login or login in candidates or login in already_done:
                continue
            candidates[login] = {
                "login":        login,
                "followers":    u.get("followers", 0),
                "public_repos": u.get("public_repos", 0),
            }
            added += 1
        print(f"  → {added} new candidates (pool: {len(candidates)})")
        time.sleep(3)

    print(f"\nTotal new candidates to verify: {len(candidates)}")
    if not candidates:
        print("Nothing new to process — all candidates already handled.")
        return

    # ── Phase 2: verification ─────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Phase 2: Verifying (min score: {min_score} / {sum(SCORE_WEIGHTS.values())}) …")
    print("=" * 60 + "\n")

    processed = 0
    total     = len(candidates)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(verify_user, c["login"], c["followers"], c["public_repos"]): c["login"]
            for c in candidates.values()
        }

        for future in as_completed(futures):
            login = futures[future]
            processed += 1

            try:
                result = future.result()
            except Exception as e:
                print(f"  [{processed}/{total}] {login} — ERROR: {e}", flush=True)
            else:
                if result is None:
                    print(f"  [{processed}/{total}] {login} — no repos, skipped", flush=True)
                else:
                    score = result["frontend_score"]
                    if score >= min_score:
                        _append_csv(output, result)     # ← write immediately
                        verified_count += 1
                        signals_str = "  ".join(
                            k.replace("has_frontend_", "")
                            for k, v in result.items()
                            if k.startswith("has_") and v == 1
                        )
                        print(
                            f"  [{processed}/{total}] ✓ {login:<25} score={score}"
                            f"  [{signals_str}]  saved={verified_count}",
                            flush=True,
                        )
                    else:
                        print(f"  [{processed}/{total}] ✗ {login:<25} score={score}", flush=True)

            # ── Checkpoint: always mark as done, pass or fail ─────
            _save_progress(progress_file, login)

            if verified_count >= limit:
                print("\n  Target reached — stopping.")
                for f in futures:
                    f.cancel()
                break

    print("\n" + "=" * 60)
    print(f"Done. {verified_count} verified Frontend profiles saved → {output}")
    print(f"Resume file: {progress_file}")
    print("=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect verified Frontend Developer profiles. Re-run same command to resume."
    )
    parser.add_argument("--limit",     type=int, default=1000,                   help="Profiles to collect (default: 1000)")
    parser.add_argument("--output",    type=str, default="frontend_profiles.csv", help="Output CSV (default: frontend_profiles.csv)")
    parser.add_argument("--min-score", type=int, default=MIN_SCORE_DEFAULT,      help=f"Min score to keep (default: {MIN_SCORE_DEFAULT}, max: {sum(SCORE_WEIGHTS.values())})")
    args = parser.parse_args()
    collect(limit=args.limit, output=args.output, min_score=args.min_score)