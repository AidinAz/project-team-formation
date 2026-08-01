

import os
import re
import csv
import sys
import time
import base64
import argparse
import requests
from collections import Counter

# ── Inline dependency parsers (no external file required) ─────────────────────

def _parse_requirements_txt(content: str) -> set:
    deps = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        if line.startswith(("git+", "http://", "https://")):
            continue
        name = re.split(r"[><=!;\[# ~]", line)[0].strip().lower()
        if name:
            deps.add(name)
    return deps


def _parse_pyproject_toml(content: str) -> set:
    deps = set()
    for block in re.findall(r'dependencies\s*=\s*\[([^\]]*)\]',
                            content, re.DOTALL | re.IGNORECASE):
        for item in re.findall(r'["\']([^"\']+)["\']', block):
            name = re.split(r'[><=!;\[@\s~]', item)[0].strip().lower()
            if name:
                deps.add(name)
    in_dep = False
    for line in content.splitlines():
        s = line.strip()
        if re.match(r'\[tool\.poetry.*dependencies\]', s, re.IGNORECASE):
            in_dep = True
            continue
        if s.startswith('[') and in_dep:
            in_dep = False
            continue
        if in_dep and s and not s.startswith('#'):
            m = re.match(r'^([a-zA-Z0-9_\-]+)\s*=', s)
            if m and m.group(1).lower() not in ('python', 'optional', 'source', 'version'):
                deps.add(m.group(1).lower())
    return deps

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GITHUB_TOKEN2 = os.environ.get("GITHUB_TOKEN2", "")
GITHUB_TOKENS = [t for t in [GITHUB_TOKEN, GITHUB_TOKEN2] if t]
_token_idx    = 0

MIN_SCORE_DEFAULT = 6
DEFAULT_LIMIT     = 200
DEFAULT_OUTPUT    = "csvs/pure_python_backend_profiles.csv"

SEARCH_QUERIES = [
    'type:user "django developer" in:bio followers:>20',
    'type:user "flask developer" in:bio followers:>20',
    'type:user "python web developer" in:bio followers:>20',
    'type:user "django" in:bio language:python followers:>30',
    'type:user "fastapi" in:bio language:python followers:>20',
    'type:user "python backend" in:bio followers:>20',
    'type:user "web developer" in:bio language:python followers:>50',
    'type:user "full stack python" in:bio followers:>20',
    'type:user "python developer" in:bio followers:>100',
    'type:user "rest api" in:bio language:python followers:>30',
    'type:user "software engineer" in:bio language:python followers:>150',
]

SCORE_WEIGHTS = {
    "has_web_framework_dep": 4,
    "has_db_dep":            2,
    "has_api_topic":         2,
    "has_python_primary":    1,
    "has_web_keywords":      1,
}

WEB_FRAMEWORK_DEPS = {
    "django", "flask", "fastapi", "tornado", "bottle", "falcon",
    "django-rest-framework", "djangorestframework",
    "django-extensions", "django-heroku",
    "flask-sqlalchemy", "flask-login", "flask-wtf", "flask-cors",
    "uvicorn", "starlette", "aiohttp",
}

DB_DEPS = {
    "psycopg2", "psycopg2-binary", "mysqlclient", "mysql-connector-python",
    "sqlalchemy", "alembic", "pymongo", "motor",
    "redis", "aioredis", "django-redis",
    "sqlite3",  # built-in but sometimes listed
    "tortoise-orm", "databases",
}

API_TOPICS = {
    "api", "rest", "rest-api", "restful", "restful-api",
    "backend", "web", "web-development", "web-app",
    "django", "flask", "fastapi",
    "python", "python-web",
}

WEB_KEYWORDS = {
    "api", "backend", "web", "server", "service",
    "django", "flask", "fastapi", "rest",
}

# Disqualifiers — if ANY of these are found, reject the profile
DOCKER_SIGNALS = {
    "dockerfile", "docker-compose", "docker",  # topics
}
DOCKER_DEP_SIGNALS = {"docker", "docker-compose"}
KUBERNETES_TOPICS = {
    "kubernetes", "k8s", "helm", "kubectl", "kustomize",
    "terraform", "ansible", "devops", "infrastructure",
}
INFRA_DEPS = {
    "kubernetes", "boto3", "google-cloud-storage", "azure-storage-blob",
    "ansible", "terraform",
}

FIELDNAMES = [
    "login", "profile_url", "followers", "public_repos",
    "backend_score",
    "has_web_framework_dep", "has_db_dep", "has_api_topic",
    "has_python_primary", "has_web_keywords",
    "disqualified_by",
    "top_languages", "matched_topics", "matched_deps",
]

_session = requests.Session()

def _get_token():
    global _token_idx
    if not GITHUB_TOKENS:
        return ""
    tok = GITHUB_TOKENS[_token_idx % len(GITHUB_TOKENS)]
    _token_idx += 1
    return tok

def _gh_get(url, params=None):
    tok = _get_token()
    headers = {"Accept": "application/vnd.github.v3+json"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(3):
        try:
            resp = _session.get(url, headers=headers, params=params, timeout=15)
            if resp.status_code == 403:
                reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 61))
                wait = max(reset - time.time(), 0) + 2
                print(f"  [rate limit] sleeping {wait:.0f}s …", flush=True)
                time.sleep(wait)
                continue
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
        except Exception:
            time.sleep(2 ** attempt)
    return None

def _fetch_user_repos(login):
    repos, page = [], 1
    while len(repos) < 50:
        data = _gh_get(
            f"https://api.github.com/users/{login}/repos",
            {"type": "owner", "sort": "pushed", "per_page": 30, "page": page},
        )
        if not data:
            break
        repos.extend(data)
        if len(data) < 30:
            break
        page += 1
    return repos[:50]

def _fetch_python_deps(login, repo_name):
    deps = set()
    branch_data = _gh_get(f"https://api.github.com/repos/{login}/{repo_name}")
    branch = (branch_data or {}).get("default_branch", "main")
    for fname in ["requirements.txt", "pyproject.toml"]:
        cdata = _gh_get(
            f"https://api.github.com/repos/{login}/{repo_name}/contents/{fname}",
            {"ref": branch},
        )
        if not cdata or "content" not in cdata:
            continue
        try:
            raw = base64.b64decode(cdata["content"]).decode("utf-8", errors="replace")
            if fname == "requirements.txt":
                deps.update(_parse_requirements_txt(raw))
            elif fname == "pyproject.toml":
                deps.update(_parse_pyproject_toml(raw))
        except Exception:
            pass
    return deps

def _check_dockerfile(login, repo_name, branch):
    """Returns True if a Dockerfile or docker-compose.yml exists."""
    for fname in ["Dockerfile", "dockerfile", "docker-compose.yml", "docker-compose.yaml"]:
        data = _gh_get(
            f"https://api.github.com/repos/{login}/{repo_name}/contents/{fname}",
            {"ref": branch},
        )
        if data and "content" in data:
            return True
    return False

def gh_search_users(query, max_results=200):
    users, per_page = [], 30
    for page in range(1, (max_results // per_page) + 2):
        data = _gh_get(
            "https://api.github.com/search/users",
            {"q": query, "per_page": per_page, "page": page, "sort": "followers"},
        )
        if not data or "items" not in data:
            break
        users.extend(data["items"])
        if len(data["items"]) < per_page or len(users) >= max_results:
            break
        time.sleep(0.5)
    return users[:max_results]

def _count_saved(output_file):
    if not os.path.exists(output_file):
        return 0
    with open(output_file, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1

def _load_progress(progress_file):
    if not os.path.exists(progress_file):
        return set()
    with open(progress_file, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

def _save_progress(progress_file, login):
    with open(progress_file, "a", encoding="utf-8") as f:
        f.write(login + "\n")

def _write_row(output_file, row):
    first = not os.path.exists(output_file)
    with open(output_file, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if first:
            w.writeheader()
        w.writerow(row)

def verify_user(login, followers, public_repos):
    repos = _fetch_user_repos(login)
    if not repos:
        return None

    all_languages  = Counter()
    matched_topics = set()
    matched_deps   = set()
    matched_kws    = set()
    docker_found   = False
    k8s_found      = False

    for repo in repos:
        lang   = repo.get("language") or ""
        topics = [t.lower() for t in (repo.get("topics") or [])]
        name   = repo.get("name", "").lower().replace("-", " ").replace("_", " ")
        desc   = (repo.get("description") or "").lower()
        branch = repo.get("default_branch", "main")

        if lang:
            all_languages[lang] += 1

        for t in topics:
            if t in API_TOPICS:
                matched_topics.add(t)
            if t in DOCKER_SIGNALS or t in KUBERNETES_TOPICS:
                if t in KUBERNETES_TOPICS:
                    k8s_found = True
                else:
                    docker_found = True

        combined = name + " " + desc
        for kw in WEB_KEYWORDS:
            if kw in combined:
                matched_kws.add(kw)

        if lang == "Python":
            deps = _fetch_python_deps(login, repo.get("name", ""))
            matched_deps |= deps
            if deps & INFRA_DEPS:
                k8s_found = True
            if not docker_found:
                docker_found = _check_dockerfile(login, repo.get("name", ""), branch)

    # Apply disqualifiers
    disqualified_by = ""
    if k8s_found:
        disqualified_by = "kubernetes/terraform/infra signal"
    elif docker_found and not (matched_deps & WEB_FRAMEWORK_DEPS):
        # Docker alone is not disqualifying if they have strong web framework signal
        # Only disqualify if Docker is present WITHOUT web framework
        disqualified_by = "docker without web framework"

    has_web_fw  = bool(matched_deps & WEB_FRAMEWORK_DEPS)
    has_db      = bool(matched_deps & DB_DEPS)
    has_topic   = bool(matched_topics)
    has_py      = bool(all_languages.get("Python", 0))
    has_kws     = bool(matched_kws)

    signals = {
        "has_web_framework_dep": 1 if has_web_fw else 0,
        "has_db_dep":            1 if has_db     else 0,
        "has_api_topic":         1 if has_topic  else 0,
        "has_python_primary":    1 if has_py     else 0,
        "has_web_keywords":      1 if has_kws    else 0,
    }
    score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":                login,
        "profile_url":          f"https://github.com/{login}",
        "followers":            followers,
        "public_repos":         public_repos,
        "backend_score":        score,
        **signals,
        "disqualified_by":      disqualified_by,
        "top_languages":        ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":       ", ".join(sorted(matched_topics)),
        "matched_deps":         ", ".join(sorted(matched_deps & (WEB_FRAMEWORK_DEPS | DB_DEPS))),
    }

def collect(limit, output, min_score):
    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else ".", exist_ok=True)
    progress_file  = output + ".progress"
    already_done   = _load_progress(progress_file)
    verified_count = _count_saved(output)

    if verified_count > 0:
        print(f"Resuming: {verified_count} already saved, {len(already_done)} processed.")

    print("Phase 1: Searching for pure Python backend candidates …")
    candidates = {}
    for query in SEARCH_QUERIES:
        if len(candidates) >= limit * 4:
            break
        print(f"  Query: {query}")
        users = gh_search_users(query, max_results=200)
        for u in users:
            login = u.get("login", "")
            if login and login not in candidates:
                candidates[login] = u
        print(f"    → {len(users)} found, {len(candidates)} total unique")
        time.sleep(1)

    new_candidates = {k: v for k, v in candidates.items() if k not in already_done}
    print(f"\nTotal new candidates to verify: {len(new_candidates)}")
    print(f"Phase 2: Verifying (min score: {min_score}, no Docker/K8s allowed) …")

    total = len(new_candidates)
    processed = 0

    for login, user_data in new_candidates.items():
        if verified_count >= limit:
            break
        processed += 1
        try:
            result = verify_user(login, user_data.get("followers", 0), user_data.get("public_repos", 0))
        except Exception as e:
            print(f"  [{processed}/{total}] {login} — ERROR: {e}", flush=True)
            _save_progress(progress_file, login)
            continue

        _save_progress(progress_file, login)

        if result is None:
            print(f"  [{processed}/{total}] ✗ {login:<25} no repos", flush=True)
            continue

        score = result["backend_score"]
        disq  = result["disqualified_by"]

        if disq:
            print(f"  [{processed}/{total}] ✗ {login:<25} DISQUALIFIED: {disq}", flush=True)
        elif score >= min_score:
            _write_row(output, result)
            verified_count += 1
            print(f"  [{processed}/{total}] ✓ {login:<25} score={score}  deps=[{result['matched_deps'][:50]}]  saved={verified_count}", flush=True)
        else:
            print(f"  [{processed}/{total}] ✗ {login:<25} score={score}", flush=True)

        time.sleep(0.5)

    print(f"\nDone — {verified_count} pure Python backend profiles saved to {output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect Python backend developers without Docker/Kubernetes signal."
    )
    parser.add_argument("--limit",     type=int, default=DEFAULT_LIMIT,     help=f"Max profiles (default: {DEFAULT_LIMIT})")
    parser.add_argument("--output",    type=str, default=DEFAULT_OUTPUT,    help=f"Output CSV (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--min-score", type=int, default=MIN_SCORE_DEFAULT, help=f"Min score (default: {MIN_SCORE_DEFAULT})")
    args = parser.parse_args()
    collect(limit=args.limit, output=args.output, min_score=args.min_score)