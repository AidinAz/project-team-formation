

import os
import re
import csv
import sys
import json
import time
import base64
import argparse
import requests
from collections import Counter

# ── Inline dependency parsers (no external file required) ─────────────────────
# These replace the dep_parsers_v6 import so the collector is self-contained.

def _parse_requirements_txt(content: str) -> set:
    """Extract package names from requirements.txt."""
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
    """Extract package names from pyproject.toml (PEP 621 and Poetry)."""
    deps = set()
    # PEP 621 / Hatch / PDM: dependencies = ["pkg>=1.0", ...]
    for block in re.findall(r'dependencies\s*=\s*\[([^\]]*)\]',
                            content, re.DOTALL | re.IGNORECASE):
        for item in re.findall(r'["\']([^"\']+)["\']', block):
            name = re.split(r'[><=!;\[@\s~]', item)[0].strip().lower()
            if name:
                deps.add(name)
    # Poetry: [tool.poetry.dependencies] section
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

# ── Config ────────────────────────────────────────────────────────────────────
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GITHUB_TOKEN2 = os.environ.get("GITHUB_TOKEN2", "")
GITHUB_TOKENS = [t for t in [GITHUB_TOKEN, GITHUB_TOKEN2] if t]
_token_idx = 0

MIN_SCORE_DEFAULT = 6
DEFAULT_LIMIT     = 300
DEFAULT_OUTPUT    = "csvs/llm_engineer_profiles.csv"

SEARCH_QUERIES = [
    'type:user "llm engineer" in:bio followers:>20',
    'type:user "ai engineer" in:bio followers:>30',
    'type:user "langchain" in:bio followers:>20',
    'type:user "rag" in:bio language:python followers:>20',
    'type:user "llm" in:bio language:python followers:>30',
    'type:user "generative ai" in:bio followers:>20',
    'type:user "ml engineer" in:bio language:python followers:>50',
    'type:user "machine learning engineer" in:bio followers:>50',
    'type:user "llmops" in:bio followers:>15',
    'type:user "mlops" in:bio language:python followers:>40',
    'type:user "openai" in:bio language:python followers:>30',
    'type:user "huggingface" in:bio followers:>30',
    'type:user "model serving" in:bio followers:>20',
    'type:user "vector database" in:bio followers:>15',
]

SCORE_WEIGHTS = {
    "has_llm_framework_dep": 4,   # langchain/openai/hf — hardest signal
    "has_ml_lib_dep":        2,   # torch/sklearn/tf
    "has_serving_dep":       2,   # fastapi/flask/gradio
    "has_llm_topic":         2,   # repo topics
    "has_llm_language":      1,   # Python
    "has_llm_keywords":      1,   # name/desc keywords
}

# Dependencies that confirm LLM / AI work
LLM_FRAMEWORK_DEPS = {
    "langchain", "langchain-core", "langchain-community", "langchain-openai",
    "langsmith", "openai", "anthropic", "cohere",
    "llama-index", "llama-cpp-python",
    "transformers", "huggingface-hub", "sentence-transformers",
    "diffusers", "accelerate", "peft", "trl",
    "chromadb", "pinecone-client", "weaviate-client",
    "qdrant-client", "faiss-cpu", "faiss-gpu",
    "vllm", "ctransformers", "text-generation",
    "tiktoken", "tokenizers",
}

ML_LIB_DEPS = {
    "torch", "torchvision", "torchaudio",
    "tensorflow", "keras",
    "scikit-learn", "sklearn", "xgboost", "lightgbm", "catboost",
    "numpy", "pandas", "scipy",
}

SERVING_DEPS = {
    "fastapi", "uvicorn", "starlette",
    "flask", "django", "aiohttp",
    "gradio", "streamlit",
}

LLM_TOPICS = {
    "llm", "llms", "rag", "genai", "generative-ai", "chatbot",
    "langchain", "openai", "huggingface", "gpt", "transformer",
    "nlp", "natural-language-processing", "embeddings",
    "vector-database", "vector-search", "semantic-search",
    "ai", "artificial-intelligence", "machine-learning",
    "deep-learning", "neural-network", "mlops",
    "model-serving", "inference", "fine-tuning",
}

LLM_KEYWORDS = {
    "llm", "rag", "chatbot", "gpt", "embedding", "vector",
    "langchain", "openai", "huggingface", "transformer",
    "generative", "inference", "fine-tune", "finetune",
    "prompt", "agent", "chat", "qa", "question-answering",
}

LLM_LANGUAGES = {"Python"}

FIELDNAMES = [
    "login", "profile_url", "followers", "public_repos",
    "llm_score",
    "has_llm_framework_dep", "has_ml_lib_dep", "has_serving_dep",
    "has_llm_topic", "has_llm_language", "has_llm_keywords",
    "top_languages", "matched_topics", "matched_deps",
]

# ── GitHub helpers ────────────────────────────────────────────────────────────

_session = requests.Session()

def _get_token() -> str:
    global _token_idx
    if not GITHUB_TOKENS:
        return ""
    tok = GITHUB_TOKENS[_token_idx % len(GITHUB_TOKENS)]
    _token_idx += 1
    return tok

def _gh_get(url: str, params: dict = None) -> dict | None:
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
            if resp.status_code == 404:
                return None
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            time.sleep(2 ** attempt)
    return None

def _fetch_user_repos(login: str) -> list:
    repos = []
    page = 1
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

def _fetch_deps(login: str, repo: str, lang: str) -> set:
    """
    Fetch deps from requirements.txt, pyproject.toml, or setup.cfg.
    Runs for Python AND Jupyter Notebook repos — Jupyter repos are Python
    projects whose dominant file type is .ipynb, but they always have a
    requirements.txt or pyproject.toml alongside the notebooks.
    """
    dep_files = []
    if lang in ("Python", "Jupyter Notebook"):
        dep_files = ["requirements.txt", "pyproject.toml", "setup.cfg"]

    deps = set()
    branch_data = _gh_get(f"https://api.github.com/repos/{login}/{repo}")
    branch = (branch_data or {}).get("default_branch", "main")

    for fname in dep_files:
        content_data = _gh_get(
            f"https://api.github.com/repos/{login}/{repo}/contents/{fname}",
            {"ref": branch},
        )
        if not content_data or "content" not in content_data:
            continue
        import base64
        try:
            raw = base64.b64decode(content_data["content"]).decode("utf-8", errors="replace")
            if fname == "requirements.txt":
                deps.update(_parse_requirements_txt(raw))
            elif fname == "pyproject.toml":
                deps.update(_parse_pyproject_toml(raw))
        except Exception:
            pass
    return deps

def gh_search_users(query: str, max_results: int = 200) -> list:
    users = []
    per_page = 30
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

# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _count_saved(output_file: str) -> int:
    if not os.path.exists(output_file):
        return 0
    with open(output_file, encoding="utf-8") as f:
        return sum(1 for line in f) - 1

def _load_progress(progress_file: str) -> set:
    if not os.path.exists(progress_file):
        return set()
    with open(progress_file, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

def _save_progress(progress_file: str, login: str) -> None:
    with open(progress_file, "a", encoding="utf-8") as f:
        f.write(login + "\n")

def _write_row(output_file: str, row: dict) -> None:
    first_write = not os.path.exists(output_file)
    with open(output_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if first_write:
            writer.writeheader()
        writer.writerow(row)

# ── Verification ──────────────────────────────────────────────────────────────

def verify_user(login: str, followers: int, public_repos: int) -> dict | None:
    repos = _fetch_user_repos(login)
    if not repos:
        return None

    all_languages  = Counter()
    matched_topics = set()
    matched_deps   = set()
    matched_kws    = set()

    for repo in repos:
        lang   = repo.get("language") or ""
        topics = [t.lower() for t in (repo.get("topics") or [])]
        name   = repo.get("name", "").lower().replace("-", " ").replace("_", " ")
        desc   = (repo.get("description") or "").lower()

        if lang:
            all_languages[lang] += 1

        for t in topics:
            if t in LLM_TOPICS:
                matched_topics.add(t)

        combined = name + " " + desc
        for kw in LLM_KEYWORDS:
            if kw in combined:
                matched_kws.add(kw)

        if lang in ("Python", "Jupyter Notebook"):
            deps = _fetch_deps(login, repo.get("name", ""), lang)
            matched_deps |= {d for d in deps if d in LLM_FRAMEWORK_DEPS | ML_LIB_DEPS | SERVING_DEPS}

    has_llm_fw  = bool(matched_deps & LLM_FRAMEWORK_DEPS)
    has_ml_lib  = bool(matched_deps & ML_LIB_DEPS)
    has_serving = bool(matched_deps & SERVING_DEPS)
    has_topic   = bool(matched_topics)
    has_lang    = bool(all_languages.get("Python", 0) or all_languages.get("Jupyter Notebook", 0))
    has_kws     = bool(matched_kws)

    signals = {
        "has_llm_framework_dep": 1 if has_llm_fw  else 0,
        "has_ml_lib_dep":        1 if has_ml_lib  else 0,
        "has_serving_dep":       1 if has_serving else 0,
        "has_llm_topic":         1 if has_topic   else 0,
        "has_llm_language":      1 if has_lang    else 0,
        "has_llm_keywords":      1 if has_kws     else 0,
    }
    score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":                login,
        "profile_url":          f"https://github.com/{login}",
        "followers":            followers,
        "public_repos":         public_repos,
        "llm_score":            score,
        **signals,
        "top_languages":        ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":       ", ".join(sorted(matched_topics)),
        "matched_deps":         ", ".join(sorted(matched_deps)),
    }

# ── Main pipeline ─────────────────────────────────────────────────────────────

def collect(limit: int, output: str, min_score: int) -> None:
    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else ".", exist_ok=True)
    progress_file = output + ".progress"
    already_done  = _load_progress(progress_file)
    verified_count = _count_saved(output)

    if verified_count > 0:
        print(f"Resuming: {verified_count} already saved, {len(already_done)} processed.")

    print("Phase 1: Searching for LLM engineer candidates …")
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
    print(f"Phase 2: Verifying (min score: {min_score} / {sum(SCORE_WEIGHTS.values())}) …")

    total     = len(new_candidates)
    processed = 0

    for login, user_data in new_candidates.items():
        if verified_count >= limit:
            break

        processed += 1
        followers    = user_data.get("followers", 0)
        public_repos = user_data.get("public_repos", 0)

        try:
            result = verify_user(login, followers, public_repos)
        except Exception as e:
            print(f"  [{processed}/{total}] {login} — ERROR: {e}", flush=True)
            _save_progress(progress_file, login)
            continue

        _save_progress(progress_file, login)

        if result is None:
            print(f"  [{processed}/{total}] ✗ {login:<25} no repos", flush=True)
            continue

        score = result["llm_score"]
        if score >= min_score:
            _write_row(output, result)
            verified_count += 1
            deps_str = result["matched_deps"][:60]
            print(
                f"  [{processed}/{total}] ✓ {login:<25} score={score}"
                f"  deps=[{deps_str}]  saved={verified_count}",
                flush=True,
            )
        else:
            print(f"  [{processed}/{total}] ✗ {login:<25} score={score}", flush=True)

        time.sleep(0.5)

    print(f"\nDone — {verified_count} LLM engineer profiles saved to {output}")

# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect verified LLM / AI engineer GitHub profiles."
    )
    parser.add_argument("--limit",     type=int, default=DEFAULT_LIMIT,     help=f"Max profiles to save (default: {DEFAULT_LIMIT})")
    parser.add_argument("--output",    type=str, default=DEFAULT_OUTPUT,    help=f"Output CSV path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--min-score", type=int, default=MIN_SCORE_DEFAULT, help=f"Min score to keep (default: {MIN_SCORE_DEFAULT}, max: {sum(SCORE_WEIGHTS.values())})")
    args = parser.parse_args()
    collect(limit=args.limit, output=args.output, min_score=args.min_score)