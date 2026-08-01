

import os
import csv
import time
import argparse
from collections import Counter

import requests

# ── Config ────────────────────────────────────────────────────────────────────

GITHUB_TOKEN       = os.environ.get("GITHUB_TOKEN", "")
MAX_REPOS_TO_CHECK = 20
MIN_SCORE_DEFAULT  = 6

_SESSION = requests.Session()
_SESSION.headers.update({
    "Accept": "application/vnd.github.v3+json",
    **({"Authorization": f"Bearer {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}),
})

# ── Signal definitions ────────────────────────────────────────────────────────

NATIVE_MOBILE_LANGUAGES = {
    "Kotlin", "Swift", "Objective-C", "Objective-C++", "Java",
}

NATIVE_MOBILE_TOPICS = {
    "android", "ios", "macos", "watchos", "tvos",
    "android-library", "ios-library",
    "jetpack", "jetpack-compose", "compose", "swiftui", "uikit",
    "kotlin", "kotlin-android", "kotlin-multiplatform", "kmp",
    "kotlin-extension", "kotlin-library", "coroutines",
    "swift", "swift-package", "swift-package-manager", "spm",
    "android-sdk", "android-ui", "android-animation",
    "recyclerview", "viewpager", "room", "retrofit", "okhttp",
    "glide", "picasso", "dagger", "hilt", "rxjava", "rxandroid",
    "cocoapods", "alamofire", "rxswift", "combine",
    "mobile", "mobile-library", "library", "open-source", "hacktoberfest",
}

NATIVE_MOBILE_KEYWORDS = {
    "android", "ios", "iphone", "ipad",
    "library", "lib", "sdk", "toolkit", "extension", "plugin",
    "util", "utilities", "helper", "helpers", "component",
    "view", "widget", "layout", "animation", "transition",
    "recyclerview", "adapter", "fragment", "activity",
    "kotlin", "coroutine", "flow", "jetpack", "compose",
    "swift", "swiftui", "uikit", "foundation",
    "glide", "picasso", "retrofit", "okhttp", "room",
    "dagger", "hilt", "timber", "rxjava", "lottie",
}

# Android-specific signals used to filter out backend Java developers
ANDROID_CONFIRM_TOPICS = {
    "android", "android-library", "kotlin", "jetpack",
    "recyclerview", "android-sdk", "android-ui",
}
ANDROID_CONFIRM_KWS = {"android", "kotlin", "jetpack"}

SCORE_WEIGHTS = {
    "has_native_lang":     3,
    "has_native_topics":   4,
    "has_native_keywords": 2,
    "has_many_repos":      1,
}

FIELDNAMES = [
    "login", "profile_url", "followers", "public_repos",
    "mobile_score",
    "has_mobile_language", "has_mobile_topics",
    "has_mobile_deps", "has_mobile_keywords", "has_mobile_config",
    "top_languages", "matched_topics", "matched_deps",
]

SEARCH_QUERIES = [
    'type:user language:kotlin followers:>200',
    'type:user language:swift followers:>200',
    'type:user language:java followers:>300 "android" in:bio',
    'type:user "android library" in:bio followers:>50',
    'type:user "ios library" in:bio followers:>50',
    'type:user "kotlin library" in:bio followers:>50',
    'type:user "swift library" in:bio followers:>50',
    'type:user "android sdk" in:bio followers:>50',
    'type:user "ios sdk" in:bio followers:>50',
    'type:user "open source" in:bio language:kotlin followers:>100',
    'type:user "open source" in:bio language:swift followers:>100',
    'type:user "android developer" in:bio followers:>200',
    'type:user "ios developer" in:bio followers:>200',
    'type:user "jetpack" in:bio followers:>50',
    'type:user "coroutines" in:bio followers:>50',
    'type:user "swiftui" in:bio followers:>100',
    'type:user "kotlin multiplatform" in:bio followers:>50',
    'type:user "google developer" in:bio language:kotlin followers:>50',
]

# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_progress(progress_file: str) -> set:
    processed = set()
    if os.path.exists(progress_file):
        with open(progress_file, encoding="utf-8") as f:
            for line in f:
                login = line.strip()
                if login:
                    processed.add(login)
    return processed


def _save_progress(progress_file: str, login: str) -> None:
    with open(progress_file, "a", encoding="utf-8") as f:
        f.write(login + "\n")


def _count_saved(output_file: str) -> int:
    if not os.path.exists(output_file):
        return 0
    with open(output_file, encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def _append_csv(output_file: str, row: dict) -> None:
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

# ── Core verification ─────────────────────────────────────────────────────────

def verify_user(login: str, followers: int, public_repos: int) -> dict | None:
    repos = gh_get(
        f"https://api.github.com/users/{login}/repos",
        {"type": "owner", "sort": "pushed", "per_page": MAX_REPOS_TO_CHECK},
    )
    if not repos or not isinstance(repos, list):
        return None
    repos = [r for r in repos if not r.get("fork", False)][:MAX_REPOS_TO_CHECK]
    if not repos:
        return None

    all_languages  = Counter()
    matched_topics = set()
    matched_kws    = set()

    for repo in repos:
        lang   = repo.get("language") or ""
        topics = [t.lower() for t in (repo.get("topics") or [])]
        desc   = (repo.get("description") or "").lower()
        name   = repo.get("name", "").lower().replace("-", " ").replace("_", " ")

        if lang:
            all_languages[lang] += 1
        for t in topics:
            if t in NATIVE_MOBILE_TOPICS:
                matched_topics.add(t)
        combined = name + " " + desc
        matched_kws |= {kw for kw in NATIVE_MOBILE_KEYWORDS if kw in combined}

    native_langs = {l for l in all_languages if l in NATIVE_MOBILE_LANGUAGES}

    # Filter: Java-only profiles without clear Android context are likely backend
    if native_langs == {"Java"}:
        has_android = (
            any(t in matched_topics for t in ANDROID_CONFIRM_TOPICS)
            or any(kw in matched_kws for kw in ANDROID_CONFIRM_KWS)
        )
        if not has_android:
            return None

    signals = {
        "has_native_lang":     1 if native_langs    else 0,
        "has_native_topics":   1 if matched_topics  else 0,
        "has_native_keywords": 1 if matched_kws     else 0,
        "has_many_repos":      1 if len(repos) >= 5 else 0,
    }
    score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":               login,
        "profile_url":         f"https://github.com/{login}",
        "followers":           followers,
        "public_repos":        public_repos,
        "mobile_score":        score,
        # Map to same column names as mobile_profiles.csv for compatibility
        "has_mobile_language": signals["has_native_lang"],
        "has_mobile_topics":   signals["has_native_topics"],
        "has_mobile_deps":     0,   # native library authors have sparse deps by design
        "has_mobile_keywords": signals["has_native_keywords"],
        "has_mobile_config":   signals["has_many_repos"],
        "top_languages":       ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":      ", ".join(sorted(matched_topics)),
        "matched_deps":        "",
    }

# ── Main pipeline ─────────────────────────────────────────────────────────────

def collect(limit: int, output: str, min_score: int) -> None:
    progress_file = output.replace(".csv", "_mobilelib_progress.txt")

    already_done   = _load_progress(progress_file)
    verified_count = _count_saved(output)

    if already_done:
        print(f"Resuming: {verified_count} already saved, {len(already_done)} already processed.")
    else:
        print("Starting fresh run.")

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
        print("Nothing new to process.")
        return

    print("\n" + "=" * 60)
    print(f"Phase 2: Verifying (min score: {min_score} / {sum(SCORE_WEIGHTS.values())}) …")
    print("=" * 60 + "\n")

    processed = 0
    total     = len(candidates)

    for c in candidates.values():
        if verified_count >= limit:
            print("\n  Target reached — stopping.")
            break

        login = c["login"]
        processed += 1

        try:
            result = verify_user(login, c["followers"], c["public_repos"])
        except Exception as e:
            print(f"  [{processed}/{total}] {login} — ERROR: {e}", flush=True)
            _save_progress(progress_file, login)
            continue

        _save_progress(progress_file, login)

        if result is None:
            print(f"  [{processed}/{total}] {login} — no repos / filtered, skipped", flush=True)
            continue

        score = result["mobile_score"]
        if score >= min_score:
            _append_csv(output, result)
            verified_count += 1
            print(
                f"  [{processed}/{total}] ✓ {login:<25} score={score}"
                f"  saved={verified_count}",
                flush=True,
            )
        else:
            print(f"  [{processed}/{total}] ✗ {login:<25} score={score}", flush=True)

    print("\n" + "=" * 60)
    print(f"Done. {verified_count} profiles saved → {output}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect native Android/iOS library authors."
    )
    parser.add_argument("--limit",     type=int, default=500)
    parser.add_argument("--min-score", type=int, default=MIN_SCORE_DEFAULT,
                        help=f"Min score (default: {MIN_SCORE_DEFAULT}, max: {sum(SCORE_WEIGHTS.values())})")
    parser.add_argument("--output",    type=str, default="mobile_library_profiles.csv",
                        help="Use --output mobile_profiles.csv to append to existing data")
    args = parser.parse_args()
    collect(limit=args.limit, output=args.output, min_score=args.min_score)