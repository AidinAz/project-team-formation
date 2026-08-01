

import os
import re
import json
import math
import time
import base64
import hashlib
import itertools
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from config import GITHUB_TOKENS, COMMITS_PER_REPO, EXT_TO_LANG, TOP_REPOS
from dep_parsers import DEP_FILE_PARSERS

# ── Dual-token round-robin session pool ──────────────────────────────────────
# Each token gets its own requests.Session so headers don't collide.
# _token_cycle is an infinite iterator that hands out sessions in order.

_SESSIONS = []
for _token in GITHUB_TOKENS:
    _s = requests.Session()
    _s.headers.update({
        "Accept": "application/vnd.github.v3+json",
        "Authorization": f"Bearer {_token}",
    })
    _SESSIONS.append(_s)

if not _SESSIONS:
    # Fallback: unauthenticated session (60 req/hr — not recommended)
    _s = requests.Session()
    _s.headers.update({"Accept": "application/vnd.github.v3+json"})
    _SESSIONS.append(_s)

_token_cycle = itertools.cycle(_SESSIONS)


def _next_session() -> requests.Session:
    """Return the next session in the round-robin rotation."""
    return next(_token_cycle)


# ── Cache setup ───────────────────────────────────────────────────────────────

_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache", "github_client")
os.makedirs(_CACHE_DIR, exist_ok=True)


def _cache_path(owner: str, repo: str, pushed_at: str) -> str:
    key    = f"{owner}/{repo}@{pushed_at}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return os.path.join(_CACHE_DIR, f"{digest}.json")


def _cache_load(owner: str, repo: str, pushed_at: str) -> dict | None:
    path = _cache_path(owner, repo, pushed_at)
    try:
        with open(path) as f:
            data = json.load(f)
        for key in ("lang_bytes", "lang_files", "lang_commits"):
            if key in data:
                data[key] = Counter(data[key])
        data["dependencies"] = set(data.get("dependencies", []))
        return data
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _cache_save(owner: str, repo: str, pushed_at: str, data: dict) -> None:
    path = _cache_path(owner, repo, pushed_at)
    serialisable = {
        **data,
        "lang_bytes":   dict(data.get("lang_bytes",   Counter())),
        "lang_files":   dict(data.get("lang_files",   Counter())),
        "lang_commits": dict(data.get("lang_commits",  Counter())),
        "dependencies": list(data.get("dependencies", set())),
    }
    try:
        with open(path, "w") as f:
            json.dump(serialisable, f)
    except Exception:
        pass


# ── Core request helpers ──────────────────────────────────────────────────────

def gh_get(url: str, params: dict = None):
    """
    Authenticated GET with automatic rate-limit back-off.
    Uses round-robin token rotation — each call picks the next session.
    Returns parsed JSON or None on 404 / 409.
    """
    session = _next_session()
    while True:
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code in (403, 429):
            reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 61))
            wait  = max(reset - int(time.time()), 1) + 2
            print(f"  [rate limit] sleeping {wait}s …", flush=True)
            time.sleep(wait)
            # Rotate to next session after sleeping — other token may be fresh
            session = _next_session()
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 409:
            return None
        if resp.status_code >= 500:
            time.sleep(10)
            continue
        resp.raise_for_status()
        return resp.json()


def gh_paginate(url: str, params: dict = None, max_pages: int = 10) -> list:
    """Collect all pages of a list endpoint into a single list."""
    params = dict(params or {})
    params.setdefault("per_page", 100)
    results = []
    for page in range(1, max_pages + 1):
        params["page"] = page
        data = gh_get(url, params)
        if not data or not isinstance(data, list):
            break
        results.extend(data)
        if len(data) < params["per_page"]:
            break
    return results


# ── File helpers ──────────────────────────────────────────────────────────────

def fetch_file_content(owner: str, repo: str, path: str) -> str | None:
    data = gh_get(f"https://api.github.com/repos/{owner}/{repo}/contents/{path}")
    if not data or "content" not in data:
        return None
    try:
        return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
    except Exception:
        return None


def get_repo_tree(owner: str, repo: str, branch: str) -> list[dict]:
    data = gh_get(
        f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}",
        params={"recursive": "1"},
    )
    if not data:
        return []
    return [f for f in data.get("tree", []) if f["type"] == "blob"]


# ── Language bytes via the /languages API ─────────────────────────────────────

def get_repo_languages(owner: str, repo: str) -> Counter:
    data = gh_get(f"https://api.github.com/repos/{owner}/{repo}/languages")
    if not data or not isinstance(data, dict):
        return Counter()
    return Counter(data)


# ── README text ───────────────────────────────────────────────────────────────

def fetch_readme(owner: str, repo: str) -> str:
    data = gh_get(f"https://api.github.com/repos/{owner}/{repo}/readme")
    if not data or "content" not in data:
        return ""
    try:
        raw = base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        raw = re.sub(r"```.*?```", " ", raw, flags=re.S)
        raw = re.sub(r"`[^`]+`", " ", raw)
        raw = re.sub(r"<[^>]+>", " ", raw)
        return raw
    except Exception:
        return ""


# ── Top-repo selection by signal score ───────────────────────────────────────

_BOILERPLATE_NAMES = {
    "hello-world", "helloworld", "test", "demo", "tutorial",
    "practice", "playground", "scratch", "temp", "tmp",
    "learning", "learn", "study", "course", "bootcamp",
    "first-repo", "my-first-repo", "example", "sample",
}


def _repo_signal_score(repo: dict) -> float:

    score = 0.0

    stars     = repo.get("stargazers_count", 0)
    forks     = repo.get("forks_count", 0)
    name      = repo.get("name", "").lower().replace("-", "").replace("_", "")
    desc      = repo.get("description") or ""
    lang      = repo.get("language") or ""
    topics    = repo.get("topics") or []
    size      = repo.get("size", 0)
    pushed_at = repo.get("pushed_at", "") or ""

    # Popularity (log-scaled, same formula as _popularity_weight)
    score += math.log10(1 + stars + forks * 0.5) * 3.0

    # Has description
    if len(desc.strip()) > 10:
        score += 2.0

    # Has topics (more topics = more explicit signal)
    if topics:
        score += 2.0 + min(len(topics), 5) * 0.3

    # Has a detected language
    if lang:
        score += 1.5

    # Likely has a dependency file
    if lang in ("Python", "JavaScript", "TypeScript", "Java", "Ruby",
                "PHP", "Dart", "Rust", "Go"):
        score += 2.0

    # Boilerplate penalty
    if name in _BOILERPLATE_NAMES:
        score -= 5.0

    # Size bonus/penalty
    if size >= 50:
        score += 1.0
    elif size < 5:
        score -= 2.0

    # Recency
    if pushed_at >= "2022-01-01":
        score += 1.0
    elif pushed_at < "2019-01-01":
        score -= 1.0

    return score


def select_top_repos(all_repos: list, top_n: int = TOP_REPOS) -> list:
    """
    From all non-fork repos, return the top_n by signal score.
    Always returns at least top_n repos even if all scores are low.
    """
    non_forks = [r for r in all_repos if not r.get("fork", False)]
    scored    = sorted(non_forks, key=_repo_signal_score, reverse=True)
    return scored[:top_n]


# ── Single repo aggregation ───────────────────────────────────────────────────

def collect_repo_data(owner: str, repo_info: dict) -> dict:
    """
    Collect all signals from a single repo.
    Results are cached by (owner, repo, pushed_at).
    """
    repo_name = repo_info["name"]
    branch    = repo_info.get("default_branch", "main")
    pushed_at = repo_info.get("pushed_at", "")
    stars     = repo_info.get("stargazers_count", 0)
    forks     = repo_info.get("forks_count", 0)

    cached = _cache_load(owner, repo_name, pushed_at)
    if cached is not None:
        print(f"    [cache hit]", flush=True)
        return cached

    result = {
        "name":            repo_name,
        "description":     repo_info.get("description") or "",
        "topics":          repo_info.get("topics") or [],
        "stars":           stars,
        "forks":           forks,
        "lang_bytes":      Counter(),
        "lang_files":      Counter(),
        "lang_commits":    Counter(),
        "dependencies":    set(),
        "readme_text":     "",
        "commit_messages": "",
    }

    # 0. Topics
    if not result["topics"]:
        td = gh_get(f"https://api.github.com/repos/{owner}/{repo_name}/topics") or {}
        result["topics"] = td.get("names", [])

    # 1. Language bytes
    result["lang_bytes"] = get_repo_languages(owner, repo_name)

    # 2. README
    result["readme_text"] = fetch_readme(owner, repo_name)
    if result["readme_text"]:
        print(f"    README: {len(result['readme_text'])} chars", flush=True)

    # 3. Commits: messages + SHA sample for lang_commits
    COMMIT_SAMPLE = 50
    commits = gh_paginate(
        f"https://api.github.com/repos/{owner}/{repo_name}/commits",
        {"author": owner},
        max_pages=1,
    )[:COMMIT_SAMPLE]

    messages = []
    for c in commits:
        msg = c.get("commit", {}).get("message", "")
        if msg:
            messages.append(msg.splitlines()[0])
    result["commit_messages"] = " ".join(messages)

    for c in commits:
        try:
            detail = gh_get(
                f"https://api.github.com/repos/{owner}/{repo_name}/commits/{c['sha']}"
            )
            for f in (detail or {}).get("files", []):
                ext  = os.path.splitext(f["filename"])[1].lower()
                lang = EXT_TO_LANG.get(ext)
                if lang:
                    result["lang_commits"][lang] += 1
        except Exception:
            pass

    # 4. Tree walk: lang_files + dependency file discovery
    try:
        blobs = get_repo_tree(owner, repo_name, branch)
    except Exception as e:
        print(f"    [skip tree] {repo_name}: {e}", flush=True)
        _cache_save(owner, repo_name, pushed_at, result)
        return result

    dep_files_found = {}
    for f in blobs:
        path  = f["path"]
        fname = os.path.basename(path)
        ext   = os.path.splitext(path)[1].lower()
        lang  = EXT_TO_LANG.get(ext)
        if lang:
            result["lang_files"][lang] += 1
        if fname in DEP_FILE_PARSERS:
            dep_files_found[fname] = path

    for fname, fpath in dep_files_found.items():
        content = fetch_file_content(owner, repo_name, fpath)
        if content:
            result["dependencies"].update(DEP_FILE_PARSERS[fname](content))

    _cache_save(owner, repo_name, pushed_at, result)
    return result


# ── Concurrent multi-repo processing ─────────────────────────────────────────

def collect_all_repos(
    owner: str,
    repos: list[dict],
    max_workers: int = 6,
) -> list[dict]:

    results: dict[int, dict] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(collect_repo_data, owner, repo_info): i
            for i, repo_info in enumerate(repos)
        }
        total = len(repos)
        done  = 0
        for future in as_completed(futures):
            i = futures[future]
            done += 1
            repo_name = repos[i]["name"]
            try:
                results[i] = future.result()
                print(f"  [{done}/{total}] {owner}/{repo_name} ✓", flush=True)
            except Exception as e:
                print(f"  [{done}/{total}] {owner}/{repo_name} ERROR: {e}", flush=True)
                results[i] = {
                    "name": repo_name,
                    "description": "", "topics": [], "stars": 0, "forks": 0,
                    "lang_bytes": Counter(), "lang_files": Counter(),
                    "lang_commits": Counter(), "dependencies": set(),
                    "readme_text": "", "commit_messages": "",
                }

    return [results[i] for i in range(len(repos))]