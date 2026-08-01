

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
MAX_REPOS_TO_CHECK = 20
MAX_WORKERS        = 5
MIN_SCORE_DEFAULT  = 5     # lower than generic backend (7) — dep signal weaker

_SESSION = requests.Session()
_SESSION.headers.update({
    "Accept": "application/vnd.github.v3+json",
    **({"Authorization": f"Bearer {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}),
})

# ── Signal definitions ────────────────────────────────────────────────────────

# Primary target languages for this collector
SYSTEMS_LANGUAGES = {
    "Go", "Rust", "Java", "Kotlin", "C#", "Scala",
    "Elixir", "Erlang", "Clojure", "Haskell",
}

# Topics that indicate backend/systems work in these ecosystems
SYSTEMS_BACKEND_TOPICS = {
    # Go
    "golang", "go", "gin", "echo", "fiber", "gorm", "grpc-go",
    "gorilla", "chi", "cobra", "viper", "go-kit",
    # Rust
    "rust", "actix-web", "axum", "tokio", "diesel", "sea-orm",
    "warp", "rocket", "hyper",
    # Java / Kotlin
    "java", "kotlin", "spring-boot", "spring", "quarkus", "micronaut",
    "ktor", "jpa", "hibernate", "gradle", "maven",
    "jakarta", "jooq",
    # C# / .NET
    "csharp", "dotnet", "aspnetcore", "asp-net-core", "efcore",
    "entity-framework", "dapper", "nhibernate",
    # Scala
    "scala", "akka", "play-framework", "slick", "spark",
    "cats", "zio", "http4s",
    # Generic systems/backend
    "backend", "api", "rest", "rest-api", "grpc", "microservices",
    "server", "database", "cli", "distributed", "concurrency",
    "networking", "web-server",
}

# Go-specific framework / stdlib deps in go.mod
GO_BACKEND_DEPS = {
    "gin-gonic/gin", "labstack/echo", "gofiber/fiber",
    "go-chi/chi", "gorilla/mux", "gorilla/websocket",
    "go-gorm/gorm", "jinzhu/gorm",
    "grpc/grpc-go", "google/grpc",
    "spf13/cobra", "spf13/viper",
    "go-kit/kit", "urfave/cli",
    "lib/pq", "jackc/pgx", "go-sql-driver/mysql",
    "redis/go-redis", "go-redis/redis",
    "dgrijalva/jwt-go", "golang-jwt/jwt",
    "uber-go/zap", "rs/zerolog",
    "stretchr/testify",
}

# Rust deps in Cargo.toml
RUST_BACKEND_DEPS = {
    "actix-web", "axum", "warp", "rocket", "hyper", "tide",
    "tokio", "async-std", "futures",
    "diesel", "sea-orm", "sqlx", "rusqlite",
    "serde", "serde_json", "serde_derive",
    "reqwest", "ureq", "surf",
    "redis", "deadpool-redis", "bb8",
    "jsonwebtoken", "bcrypt",
    "tracing", "log", "env_logger",
    "anyhow", "thiserror",
}

# Java / Kotlin deps in pom.xml or build.gradle
JVM_BACKEND_DEPS = {
    # Spring
    "spring-boot-starter-web", "spring-boot-starter-data-jpa",
    "spring-boot-starter-security", "spring-cloud",
    "spring-webflux", "spring-data",
    # Quarkus / Micronaut / Ktor
    "quarkus", "micronaut", "ktor-server", "ktor-client",
    # Persistence
    "hibernate", "jooq", "mybatis", "jdbi",
    "postgresql", "mysql-connector", "h2database",
    # Kotlin
    "kotlinx-coroutines", "kotlin-stdlib",
    "exposed",   # Kotlin ORM
    # Testing
    "junit", "mockito", "assertj",
}

# C# / .NET deps in .csproj or packages.config
DOTNET_BACKEND_DEPS = {
    "microsoft.aspnetcore", "microsoft.entityframeworkcore",
    "dapper", "nhibernate", "npgsql",
    "microsoft.extensions.dependencyinjection",
    "swashbuckle.aspnetcore", "automapper",
    "serilog", "nlog", "newtonsoft.json",
    "xunit", "nunit", "moq",
    "microsoft.aspnetcore.authentication",
    "polly", "masstransit", "massTransit",
}

# Combined signal keywords for repo name/description matching
BACKEND_KEYWORDS = {
    "api", "rest", "restapi", "backend", "server",
    "microservice", "microservices", "crud",
    "authentication", "authorization", "middleware",
    "graphql", "grpc", "rpc", "database", "orm",
    "gateway", "proxy", "router", "handler",
    "service", "worker", "daemon", "scheduler",
}

SCORE_WEIGHTS = {
    "has_systems_language": 2,   # higher than generic (language IS the signal)
    "has_backend_topics":   2,
    "has_backend_deps":     3,
    "has_backend_keywords": 1,
    "has_backend_config":   2,
}

FIELDNAMES = [
    "login", "profile_url", "followers", "public_repos",
    "backend_score",
    "has_systems_language", "has_backend_topics", "has_backend_deps",
    "has_backend_keywords", "has_backend_config",
    "top_languages", "matched_topics", "matched_deps",
]

# Search queries targeting systems-language developers
SEARCH_QUERIES = [
    # Go
    'type:user language:go followers:>200',
    'type:user language:go followers:>100',
    'type:user "go developer" in:bio followers:>30',
    'type:user "golang" in:bio followers:>30',
    'type:user "gin" in:bio language:go followers:>20',
    'type:user "grpc" in:bio followers:>20',
    # Rust
    'type:user language:rust followers:>100',
    'type:user language:rust followers:>50',
    'type:user "rust developer" in:bio followers:>20',
    'type:user "actix" in:bio followers:>20',
    'type:user "tokio" in:bio followers:>20',
    # Java
    'type:user language:java followers:>200',
    'type:user language:java followers:>100',
    'type:user "java developer" in:bio followers:>50',
    'type:user "spring boot" in:bio followers:>30',
    'type:user "spring" in:bio language:java followers:>30',
    # Kotlin
    'type:user language:kotlin followers:>100',
    'type:user language:kotlin followers:>50',
    'type:user "kotlin" in:bio followers:>30',
    'type:user "ktor" in:bio followers:>20',
    # C# / .NET
    'type:user language:c# followers:>100',
    'type:user "dotnet" in:bio followers:>30',
    'type:user "asp.net" in:bio followers:>30',
    'type:user "c# developer" in:bio followers:>20',
    # Scala
    'type:user language:scala followers:>100',
    'type:user "scala" in:bio followers:>30',
    'type:user "akka" in:bio followers:>20',
    # Systems backend / distributed
    'type:user "distributed systems" in:bio followers:>30',
    'type:user "backend engineer" in:bio language:go followers:>20',
    'type:user "software engineer" in:bio language:rust followers:>30',
    'type:user "software engineer" in:bio language:kotlin followers:>50',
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


# ── Dependency detection ──────────────────────────────────────────────────────

def _decode_content(data: dict) -> str:
    """Decode base64 GitHub file content to UTF-8 string."""
    if not data or "content" not in data:
        return ""
    try:
        return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _fetch_file(login: str, repo: str, path: str) -> str:
    """Fetch a file from a repo and return its decoded text content."""
    data = gh_get(f"https://api.github.com/repos/{login}/{repo}/contents/{path}")
    return _decode_content(data)


def _parse_go_mod(text: str) -> set:
    """Extract module paths from go.mod require block."""
    deps = set()
    in_require = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("require ("):
            in_require = True
            continue
        if in_require and line == ")":
            in_require = False
            continue
        if in_require or line.startswith("require "):
            # e.g. "github.com/gin-gonic/gin v1.9.1" or "require github.com/..."
            parts = line.lstrip("require ").split()
            if parts:
                mod = parts[0].lower()
                # Keep last two path segments for matching
                segs = mod.split("/")
                if len(segs) >= 2:
                    deps.add("/".join(segs[-2:]))
    return deps


def _parse_cargo_toml(text: str) -> set:
    """Extract crate names from [dependencies] section of Cargo.toml."""
    deps = set()
    in_deps = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_deps = "dependencies" in stripped.lower() and "dev" not in stripped.lower()
            continue
        if in_deps and "=" in stripped:
            name = stripped.split("=")[0].strip().lower()
            deps.add(name)
    return deps


def _parse_pom_xml(text: str) -> set:
    """Extract artifactId values from Maven pom.xml."""
    return {m.lower() for m in re.findall(r"<artifactId>([^<]+)</artifactId>", text)}


def _parse_gradle(text: str) -> set:
    """Extract dependency names from build.gradle / build.gradle.kts."""
    deps = set()
    # Match lines like: implementation("org.springframework.boot:spring-boot-starter-web:...")
    for m in re.findall(
        r"""(?:implementation|api|runtimeOnly|testImplementation)\s*[\("']([^"')]+)""",
        text,
    ):
        parts = m.split(":")
        if len(parts) >= 2:
            deps.add(parts[1].lower())
    return deps


def _parse_csproj(text: str) -> set:
    """Extract PackageReference Include values from .csproj XML."""
    return {
        m.lower()
        for m in re.findall(r'<PackageReference\s+Include="([^"]+)"', text, re.IGNORECASE)
    }


def _fetch_systems_deps(login: str, repo_name: str, lang: str) -> set:
    """
    Fetch dependencies for systems-language repos.
    Returns a set of lowercased dep name fragments.
    """
    deps: set = set()

    if lang == "Go":
        text = _fetch_file(login, repo_name, "go.mod")
        if text:
            deps |= _parse_go_mod(text)

    elif lang == "Rust":
        text = _fetch_file(login, repo_name, "Cargo.toml")
        if text:
            deps |= _parse_cargo_toml(text)

    elif lang in ("Java", "Kotlin", "Scala"):
        # Try pom.xml (Maven)
        text = _fetch_file(login, repo_name, "pom.xml")
        if text:
            deps |= _parse_pom_xml(text)
        # Try build.gradle (Groovy)
        text = _fetch_file(login, repo_name, "build.gradle")
        if text:
            deps |= _parse_gradle(text)
        # Try build.gradle.kts (Kotlin DSL)
        text = _fetch_file(login, repo_name, "build.gradle.kts")
        if text:
            deps |= _parse_gradle(text)

    elif lang == "C#":
        # Try to find a .csproj (we'd need a tree walk, so check common names)
        for csproj_name in [f"{repo_name}.csproj", "src/App.csproj", "App.csproj"]:
            text = _fetch_file(login, repo_name, csproj_name)
            if text:
                deps |= _parse_csproj(text)
                break

    return deps


# ── Backend config detection ──────────────────────────────────────────────────

BACKEND_CONFIG_FILES = {
    # Generic
    "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
    ".env.example", "nginx.conf",
    # Go
    "go.mod",
    # Rust
    "Cargo.toml",
    # Java / Kotlin
    "pom.xml", "build.gradle", "build.gradle.kts", "settings.gradle",
    # C# / .NET
    "global.json", "NuGet.Config",
    # Cloud / infra
    "serverless.yml", "app.yaml", "Procfile",
    "terraform.tf", "main.tf",
    "kubernetes.yml", "k8s.yaml",
}


def _check_backend_config(login: str, repo_name: str, branch: str) -> bool:
    data = gh_get(
        f"https://api.github.com/repos/{login}/{repo_name}/git/trees/{branch}",
        {"recursive": "1"},
    )
    if not data:
        return False
    for f in data.get("tree", []):
        if f.get("type") == "blob":
            basename = os.path.basename(f.get("path", ""))
            if basename in BACKEND_CONFIG_FILES:
                return True
    return False


# ── Core verification ─────────────────────────────────────────────────────────

def verify_user(login: str, followers: int, public_repos: int) -> dict | None:
    repos_data = gh_get(
        f"https://api.github.com/users/{login}/repos",
        {"type": "owner", "sort": "pushed", "per_page": MAX_REPOS_TO_CHECK},
    )
    if not repos_data:
        return None

    all_languages    = Counter()
    matched_topics   = set()
    matched_deps     = set()
    config_found     = False
    matched_keywords = set()

    for repo in repos_data:
        repo_name = repo.get("name", "")
        desc      = (repo.get("description") or "").lower()
        topics    = [t.lower() for t in (repo.get("topics") or [])]
        lang      = repo.get("language") or ""
        branch    = repo.get("default_branch", "main")

        if lang:
            all_languages[lang] += 1

        # Topic matching
        for t in topics:
            if t in SYSTEMS_BACKEND_TOPICS:
                matched_topics.add(t)

        # Dep detection — systems languages only
        if lang in SYSTEMS_LANGUAGES:
            deps = _fetch_systems_deps(login, repo_name, lang)
            if lang == "Go":
                matched_deps |= {d for d in deps if any(bd in d for bd in GO_BACKEND_DEPS)}
            elif lang == "Rust":
                matched_deps |= {d for d in deps if d in RUST_BACKEND_DEPS}
            elif lang in ("Java", "Kotlin", "Scala"):
                matched_deps |= {d for d in deps if any(jd in d for jd in JVM_BACKEND_DEPS)}
            elif lang == "C#":
                matched_deps |= {d for d in deps if any(nd in d for nd in DOTNET_BACKEND_DEPS)}

        # Keyword matching
        name_tokens = repo_name.lower().replace("-", " ").replace("_", " ")
        combined    = name_tokens + " " + desc
        matched_keywords |= {kw for kw in BACKEND_KEYWORDS if kw in combined}

        # Config detection
        if not config_found and lang in SYSTEMS_LANGUAGES:
            config_found = _check_backend_config(login, repo_name, branch)

    systems_langs = {l for l in all_languages if l in SYSTEMS_LANGUAGES}

    signals = {
        "has_systems_language": 1 if systems_langs    else 0,
        "has_backend_topics":   1 if matched_topics   else 0,
        "has_backend_deps":     1 if matched_deps     else 0,
        "has_backend_keywords": 1 if matched_keywords else 0,
        "has_backend_config":   1 if config_found     else 0,
    }
    backend_score = sum(SCORE_WEIGHTS[k] * v for k, v in signals.items())

    return {
        "login":                login,
        "profile_url":          f"https://github.com/{login}",
        "followers":            followers,
        "public_repos":         public_repos,
        "backend_score":        backend_score,
        "has_systems_language": signals["has_systems_language"],
        "has_backend_topics":   signals["has_backend_topics"],
        "has_backend_deps":     signals["has_backend_deps"],
        "has_backend_keywords": signals["has_backend_keywords"],
        "has_backend_config":   signals["has_backend_config"],
        "top_languages":        ", ".join(l for l, _ in all_languages.most_common(5)),
        "matched_topics":       ", ".join(sorted(matched_topics)),
        "matched_deps":         ", ".join(sorted(matched_deps)),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def collect(limit: int, output: str, min_score: int) -> None:
    progress_file = output.replace(".csv", "_progress.txt")

    already_done   = _load_progress(progress_file)
    verified_count = _count_saved(output)
    max_score      = sum(SCORE_WEIGHTS.values())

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
        print("Nothing new to process — all candidates already handled.")
        return

    print("\n" + "=" * 60)
    print(f"Phase 2: Verifying (min score: {min_score} / {max_score}) …")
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
                    score = result["backend_score"]
                    if score >= min_score:
                        _append_csv(output, result)
                        verified_count += 1
                        signals_str = "  ".join(
                            k.replace("has_", "").replace("systems_", "")
                            for k, v in result.items()
                            if k.startswith("has_") and v == 1
                        )
                        print(
                            f"  [{processed}/{total}] ✓ {login:<25} score={score}"
                            f"  [{signals_str}]  langs={result['top_languages']}"
                            f"  saved={verified_count}",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [{processed}/{total}] ✗ {login:<25} score={score}"
                            f"  langs={result['top_languages']}",
                            flush=True,
                        )

            _save_progress(progress_file, login)

            if verified_count >= limit:
                print("\n  Target reached — stopping.")
                for f in futures:
                    f.cancel()
                break

    print("\n" + "=" * 60)
    print(f"Done. {verified_count} verified profiles saved → {output}")
    print(f"Resume file: {progress_file}")
    print()
    print("Next step: add this CSV to build_training_dataset.py:")
    print('  INPUT_CSVS["Backend"].append("./csvs/systems_backend_profiles.csv")')
    print("Then re-run: extract_features_batch.py → build_training_dataset.py → train_model.py")
    print("=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Collect verified Go/Rust/Java/Kotlin/C# Backend profiles. "
            "Re-run the same command to resume."
        )
    )
    parser.add_argument(
        "--limit", type=int, default=250,
        help="Profiles to collect (default: 250)"
    )
    parser.add_argument(
        "--output", type=str, default="csvs/systems_backend_profiles.csv",
        help="Output CSV path (default: csvs/systems_backend_profiles.csv)"
    )
    parser.add_argument(
        "--min-score", type=int, default=MIN_SCORE_DEFAULT,
        help=f"Minimum score to keep a profile (default: {MIN_SCORE_DEFAULT}, "
             f"max: {sum(SCORE_WEIGHTS.values())})"
    )
    args = parser.parse_args()
    collect(limit=args.limit, output=args.output, min_score=args.min_score)