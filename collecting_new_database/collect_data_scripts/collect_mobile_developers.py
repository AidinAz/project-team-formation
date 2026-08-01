

import os
import re
import csv
import time
import base64
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# ── Config ────────────────────────────────────────────────────────────────────

GITHUB_TOKEN  = os.environ.get("GITHUB_TOKEN",  "")
MAX_REPOS_TO_CHECK = 20
MAX_WORKERS        = 5
MIN_SCORE_DEFAULT  = 7

_SESSION = requests.Session()
_SESSION.headers.update({
    "Accept": "application/vnd.github.v3+json",
    **({"Authorization": f"Bearer {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}),
})

# ── Mobile signal definitions ─────────────────────────────────────────────────

MOBILE_LANGUAGES = {
    "Swift", "Kotlin", "Dart", "Objective-C", "Objective-C++",
    "Java",   # Android-specific Java (filtered further by topics/deps)
}

MOBILE_TOPICS = {
    # Platforms
    "android", "ios", "macos", "watchos", "tvos",
    # Frameworks
    "flutter", "react-native", "reactnative", "xamarin", "ionic",
    "capacitor", "cordova", "nativescript",
    "swiftui", "uikit", "jetpack-compose", "kotlin-multiplatform",
    # Common mobile topics
    "mobile", "mobile-app", "mobile-development", "mobile-application",
    "android-app", "ios-app", "android-development", "ios-development",
    "swift", "kotlin", "dart",
    # Cross-platform
    "cross-platform", "multiplatform",
}

MOBILE_DEPS = {
    # React Native ecosystem
    "react-native", "expo", "@react-navigation/native",
    "react-native-reanimated", "react-native-screens",
    "react-native-gesture-handler", "react-native-vector-icons",
    "react-native-safe-area-context", "react-native-async-storage",
    # Flutter / Dart
    "flutter", "flutter_bloc", "provider", "riverpod", "get",
    "dio", "shared_preferences", "hive", "sqflite",
    # Android (build.gradle / pom.xml deps)
    "retrofit", "okhttp", "glide", "picasso", "room",
    "androidx.appcompat", "com.google.android", "firebase",
    "dagger", "hilt", "rxjava", "rxandroid", "coroutines",
    # iOS (package.json / podfile — CocoaPods not parsed but package.json wrappers are)
    "alamofire", "kingfisher", "snapkit", "rxswift",
    # Ionic / Capacitor
    "@ionic", "@capacitor/core", "@capacitor/android", "@capacitor/ios",
    # Xamarin / MAUI
    "xamarin.forms", "microsoft.maui",
}

MOBILE_KEYWORDS = {
    # Strong app indicators
    "android", "ios", "iphone", "ipad", "apk", "ipa",
    "mobile-app", "mobileapp", "flutter-app", "react-native-app",
    "android-app", "ios-app", "swift-app", "kotlin-app",
    # Framework keywords
    "flutter", "react-native", "reactnative", "swiftui", "uikit",
    "jetpack", "compose", "xamarin", "ionic", "capacitor",
    # Common mobile patterns
    "todoapp", "todo-app", "shopping-app", "chat-app", "news-app",
    "weather-app", "calculator-app", "fitness-app", "food-app",
    "e-commerce-app", "social-app", "music-app",
}

# Files whose presence is very strong evidence of a mobile project
MOBILE_CONFIG_FILES = {
    "AndroidManifest.xml",   # every Android project
    "Info.plist",            # every iOS project
    "pubspec.yaml",          # every Flutter project
    "Podfile",               # iOS CocoaPods
    "build.gradle",          # Android Gradle
    "*.xcodeproj",           # Xcode project (checked by extension)
    "*.xcworkspace",         # Xcode workspace
    "app.json",              # React Native / Expo
    "metro.config.js",       # React Native bundler config
    "capacitor.config.ts",   # Capacitor
    "capacitor.config.json", # Capacitor
    "ionic.config.json",     # Ionic
}

SCORE_WEIGHTS = {
    "has_mobile_language": 1,
    "has_mobile_topics":   2,
    "has_mobile_deps":     3,
    "has_mobile_keywords": 2,
    "has_mobile_config":   2,
}

# ── Search queries ────────────────────────────────────────────────────────────

SEARCH_QUERIES = [
    'type:user "android developer" in:bio followers:>20',
    'type:user "ios developer" in:bio followers:>20',
    'type:user "mobile developer" in:bio followers:>20',
    'type:user "flutter developer" in:bio followers:>20',
    'type:user "react native" in:bio followers:>20',
    'type:user "android" in:bio language:kotlin followers:>30',
    'type:user "ios" in:bio language:swift followers:>30',
    'type:user language:dart "flutter" in:bio followers:>20',
    'type:user "mobile app" in:bio followers:>20',
    'type:user "kotlin" in:bio followers:>30',
    'type:user "swift developer" in:bio followers:>20',
    'type:user "xamarin" in:bio followers:>10',
    'type:user "ionic" in:bio followers:>10',
    'type:user language:swift followers:>100',
    'type:user language:kotlin followers:>100',
    'type:user language:dart followers:>50',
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


def _fetch_deps_from_package_json(login: str, repo_name: str) -> set:
    """Parse package.json for mobile dependencies (React Native / Ionic / Capacitor)."""
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/contents/package.json"
    )
    if not data or "content" not in data:
        return set()
    try:
        import json
        raw  = base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        obj  = json.loads(raw)
        deps = set()
        for section in ("dependencies", "devDependencies"):
            deps.update(k.lower() for k in obj.get(section, {}).keys())
        return deps
    except Exception:
        return set()


def _fetch_deps_from_pubspec(login: str, repo_name: str) -> set:
    """Parse pubspec.yaml for Flutter dependencies."""
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/contents/pubspec.yaml"
    )
    if not data or "content" not in data:
        return set()
    try:
        raw  = base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        deps = set()
        in_deps = False
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped in ("dependencies:", "dev_dependencies:"):
                in_deps = True
                continue
            if in_deps:
                if stripped and not line.startswith(" ") and not line.startswith("\t"):
                    in_deps = False
                    continue
                m = re.match(r"^\s+([a-zA-Z0-9_\-]+)\s*:", line)
                if m:
                    deps.add(m.group(1).lower())
        return deps
    except Exception:
        return set()


def _check_mobile_config(login: str, repo_name: str, branch: str) -> bool:
    """
    Return True if the repo tree contains any known mobile config files.
    Checks file names and extensions (xcodeproj, xcworkspace).
    """
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/git/trees/{branch}",
        {"recursive": "1"},
    )
    if not data:
        return False

    exact_names = {
        "AndroidManifest.xml", "Info.plist", "pubspec.yaml",
        "Podfile", "build.gradle", "app.json", "metro.config.js",
        "capacitor.config.ts", "capacitor.config.json", "ionic.config.json",
    }
    mobile_exts = {".xcodeproj", ".xcworkspace"}

    for f in data.get("tree", []):
        if f.get("type") != "blob":
            continue
        path  = f.get("path", "")
        fname = os.path.basename(path)
        ext   = os.path.splitext(path)[1].lower()
        if fname in exact_names or ext in mobile_exts:
            return True

    return False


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
    config_found     = False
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

        # Signal 2: topics
        for t in topics:
            if t in MOBILE_TOPICS:
                matched_topics.add(t)

        # Signal 3: dependencies
        # React Native / Ionic / Capacitor → package.json
        if lang in ("JavaScript", "TypeScript") or any(
            t in topics for t in ("react-native", "ionic", "capacitor")
        ):
            pkg_deps = _fetch_deps_from_package_json(login, repo_name)
            matched_deps |= {d for d in pkg_deps if d in MOBILE_DEPS}

        # Flutter → pubspec.yaml
        if lang == "Dart" or "flutter" in topics:
            pub_deps = _fetch_deps_from_pubspec(login, repo_name)
            matched_deps |= {d for d in pub_deps if d in MOBILE_DEPS}

        # Signal 4: repo name + description keywords
        name_tokens = repo_name.lower().replace("-", " ").replace("_", " ")
        combined    = name_tokens + " " + desc
        matched_keywords |= {kw for kw in MOBILE_KEYWORDS if kw in combined}

        # Signal 5: mobile config files — stop checking once found
        if not config_found and lang in (
            "Swift", "Kotlin", "Java", "Dart",
            "Objective-C", "JavaScript", "TypeScript", "C#",
        ):
            config_found = _check_mobile_config(login, repo_name, branch)

    # ── Score ─────────────────────────────────────────────────────
    mobile_langs = {l for l in all_languages if l in MOBILE_LANGUAGES}

    signals = {
        "has_mobile_language": 1 if mobile_langs     else 0,
        "has_mobile_topics":   1 if matched_topics   else 0,
        "has_mobile_deps":     1 if matched_deps     else 0,
        "has_mobile_keywords": 1 if matched_keywords else 0,
        "has_mobile_config":   1 if config_found     else 0,
    }

    mobile_score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":               login,
        "profile_url":         f"https://github.com/{login}",
        "followers":           followers,
        "public_repos":        public_repos,
        "mobile_score":        mobile_score,
        "has_mobile_language": signals["has_mobile_language"],
        "has_mobile_topics":   signals["has_mobile_topics"],
        "has_mobile_deps":     signals["has_mobile_deps"],
        "has_mobile_keywords": signals["has_mobile_keywords"],
        "has_mobile_config":   signals["has_mobile_config"],
        "top_languages":       ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":      ", ".join(sorted(matched_topics)),
        "matched_deps":        ", ".join(sorted(matched_deps)),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def collect(limit: int, output: str, min_score: int) -> None:

    # ── Phase 1: candidate discovery ──────────────────────────────
    print("=" * 60)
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

            score = result["mobile_score"]
            if score >= min_score:
                verified.append(result)
                signals_str = "  ".join(
                    k.replace("has_mobile_", "") for k, v in {
                        "has_mobile_language": result["has_mobile_language"],
                        "has_mobile_topics":   result["has_mobile_topics"],
                        "has_mobile_deps":     result["has_mobile_deps"],
                        "has_mobile_keywords": result["has_mobile_keywords"],
                        "has_mobile_config":   result["has_mobile_config"],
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
    verified.sort(key=lambda x: x["mobile_score"], reverse=True)
    verified = verified[:limit]

    # ── Write CSV ─────────────────────────────────────────────────
    fieldnames = [
        "login", "profile_url", "followers", "public_repos",
        "mobile_score",
        "has_mobile_language", "has_mobile_topics", "has_mobile_deps",
        "has_mobile_keywords", "has_mobile_config",
        "top_languages", "matched_topics", "matched_deps",
    ]

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(verified)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Done. {len(verified)} verified Mobile Developer profiles saved → {output}")
    print(f"\nScore distribution (higher = more confident Mobile Dev):")
    score_dist = Counter(r["mobile_score"] for r in verified)
    for score in sorted(score_dist, reverse=True):
        bar = "█" * score_dist[score]
        print(f"  score {score}: {score_dist[score]:>4} users  {bar}")
    print(f"\nMax possible score : {sum(SCORE_WEIGHTS.values())}")
    print(f"Score weights      : {SCORE_WEIGHTS}")
    print("=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect verified Mobile Application Developer GitHub profiles."
    )
    parser.add_argument(
        "--limit", type=int, default=500,
        help="Number of verified profiles to collect (default: 500)"
    )
    parser.add_argument(
        "--output", type=str, default="mobile_profiles.csv",
        help="Output CSV filename (default: mobile_profiles.csv)"
    )
    parser.add_argument(
        "--min-score", type=int, default=MIN_SCORE_DEFAULT,
        help=(
            f"Minimum mobile score to keep a profile (default: {MIN_SCORE_DEFAULT}). "
            f"Max possible = {sum(SCORE_WEIGHTS.values())}. "
            "Raise this for stricter filtering."
        )
    )
    args = parser.parse_args()

    collect(limit=args.limit, output=args.output, min_score=args.min_score)