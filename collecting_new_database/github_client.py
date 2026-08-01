

import os
import re
import json
import time
import base64
import hashlib
import itertools
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from config import GITHUB_TOKENS, COMMITS_PER_REPO, EXT_TO_LANG
from dep_parsers import DEP_FILE_PARSERS

# ── Multi-token session pool ──────────────────────────────────────────────────
# One requests.Session per token, each carrying its own Authorization header.
# _get_session() picks the next session in round-robin order (thread-safe).

_SESSIONS = []
for token in GITHUB_TOKENS:
    s = requests.Session()
    s.headers.update({
        "Accept": "application/vnd.github.v3+json",
        "Authorization": f"Bearer {token}",
    })
    _SESSIONS.append(s)

if not _SESSIONS:
    # No tokens — fall back to unauthenticated session
    s = requests.Session()
    s.headers.update({"Accept": "application/vnd.github.v3+json"})
    _SESSIONS.append(s)

_token_cycle = itertools.cycle(range(len(_SESSIONS)))
_token_lock  = threading.Lock()

def _get_session() -> requests.Session:
    with _token_lock:
        idx = next(_token_cycle)
    return _SESSIONS[idx]

# ── Cache setup ───────────────────────────────────────────────────────────────

_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache", "github_client")
os.makedirs(_CACHE_DIR, exist_ok=True)


def _cache_path(owner: str, repo: str, pushed_at: str) -> str:

    key = f"{owner}/{repo}@{pushed_at}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return os.path.join(_CACHE_DIR, f"{digest}.json")


def _cache_load(owner: str, repo: str, pushed_at: str) -> dict | None:
    path = _cache_path(owner, repo, pushed_at)
    try:
        with open(path) as f:
            data = json.load(f)
        # Deserialise Counters (JSON stores them as plain dicts)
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
        pass  # cache write failure is non-fatal


# ── Core request helpers ──────────────────────────────────────────────────────

def gh_get(url: str, params: dict = None):

    while True:
        resp = _get_session().get(url, params=params, timeout=30)
        if resp.status_code == 403 and "rate limit" in resp.text.lower():
            reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 61))
            wait  = max(reset - int(time.time()), 1) + 2
            print(f"  [rate limit] sleeping {wait}s …", flush=True)
            time.sleep(wait)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 409:
            # 409 Conflict — repo exists but has no commits yet (empty repo)
            return None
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
    """Fetch and base64-decode a single file from a repo. Returns None on failure."""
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
        raw = re.sub(r"```.*?```", " ", raw, flags=re.S)  # fenced code blocks
        raw = re.sub(r"`[^`]+`", " ", raw)                # inline code
        raw = re.sub(r"<[^>]+>", " ", raw)                # HTML tags
        return raw
    except Exception:
        return ""


# ── Single repo aggregation ───────────────────────────────────────────────────

def collect_repo_data(owner: str, repo_info: dict) -> dict:

    repo_name = repo_info["name"]
    branch    = repo_info.get("default_branch", "main")
    pushed_at = repo_info.get("pushed_at", "")
    stars     = repo_info.get("stargazers_count", 0)
    forks     = repo_info.get("forks_count", 0)

    # ── Cache check ───────────────────────────────────────────────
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

    # ── 0. Topics — fetched here so the serial pre-loop in main.py isn't needed ─
    if not result["topics"]:
        td = gh_get(f"https://api.github.com/repos/{owner}/{repo_name}/topics") or {}
        result["topics"] = td.get("names", [])

    # ── 1. Language bytes — one API call for accurate (rate) ──────
    result["lang_bytes"] = get_repo_languages(owner, repo_name)

    # ── 2. README — one API call ──────────────────────────────────
    result["readme_text"] = fetch_readme(owner, repo_name)
    if result["readme_text"]:
        print(f"    README: {len(result['readme_text'])} chars", flush=True)

    # ── 3. Commits: messages + COMMITS_PER_REPO SHA sample ───────
    # NOTE: original used hardcoded 50 — now respects config.py value
    commits = gh_paginate(
        f"https://api.github.com/repos/{owner}/{repo_name}/commits",
        {"author": owner},
        max_pages=1,
    )[:COMMITS_PER_REPO]

    messages = []
    for c in commits:
        msg = c.get("commit", {}).get("message", "")
        if msg:
            messages.append(msg.splitlines()[0])
    result["commit_messages"] = " ".join(messages)

    # Per-SHA detail for true author language touches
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

    # ── 4. Tree walk: lang_files + dependency file discovery ──────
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