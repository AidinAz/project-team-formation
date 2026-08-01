
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import re
from functools import lru_cache


REQUIRED_FIELDS = ("team_size", "roles")


_TRUTHY = {"1", "true", "yes", "on"}


def _role_filter_enabled() -> bool:
    return os.environ.get("PTF_DISABLE_ROLE_FILTER", "").strip().lower() not in _TRUTHY

# Keywords that must appear in the project description for a role to be included.
# Roles listed here are dropped (with a warning) if none of their keywords match.
ROLE_REQUIRED_KEYWORDS: dict[str, list[str]] = {
    "Mobile": [
        "mobile", "ios", "android", "flutter", "react native",
        "swift", "kotlin", "app",
        # extended
        "swiftui", "objective-c", "jetpack compose", "xamarin", "ionic",
        "cordova", "expo", "cross-platform", "native app", "mobile app",
        "mobile-first", "smartphone", "tablet", "app store", "play store",
        "push notification", "apk", "offline-first", "wearable",
    ],
    "DataScientist": [
        "ai", "ml", "machine learning", "data", "model", "llm",
        "analytics", "prediction", "classification", "nlp", "computer vision",
        # extended
        "deep learning", "neural network", "tensorflow", "pytorch",
        "scikit-learn", "data science", "data scientist", "regression",
        "clustering", "forecasting", "recommendation", "recommender",
        "embeddings", "transformer", "generative", "gen ai", "rag",
        "fine-tuning", "vector search", "feature engineering", "training data",
        "inference", "dataset", "etl", "big data", "pandas", "statistics",
        "sentiment analysis", "anomaly detection", "segmentation", "ocr",
        "churn", "a/b test", "chatbot", "agent",
    ],
    "DevOps": [
        "devops", "deploy", "deployment", "kubernetes", "k8s", "docker",
        "ci/cd", "infrastructure", "cloud", "aws", "gcp", "azure",
        "terraform", "ansible", "helm", "pipeline", "monitoring", "scaling",
        # extended
        "cicd", "gitops", "devsecops", "sre", "site reliability",
        "jenkins", "github actions", "gitlab ci", "circleci", "argocd",
        "prometheus", "grafana", "observability", "logging", "tracing",
        "container", "containerization", "orchestration", "provisioning",
        "iac", "infrastructure as code", "serverless", "lambda", "eks",
        "ecs", "load balancing", "autoscaling", "auto-scaling", "uptime",
        "reliability", "on-call", "release pipeline", "rollout", "cdn",
        "networking", "vpc", "high availability",
    ],
    "Frontend": [
        "frontend", "front-end", "user interface", "dashboard", "web app",
        "web application", "react", "vue", "angular", "svelte",
        "website", "portal", "browser", "html", "css",
        # extended
        "ui", "ux", "ui/ux", "responsive", "spa", "single-page",
        "next.js", "nextjs", "nuxt", "remix", "tailwind", "bootstrap",
        "javascript", "typescript", "jsx", "dom", "redux", "web ui",
        "client-side", "component library", "design system", "wireframe",
        "landing page", "accessibility", "a11y", "progressive web app",
        "pwa", "storefront", "user experience",
    ],
}

# Maps the many ways an LLM might name a role onto the canonical keys used in
# ROLE_REQUIRED_KEYWORDS. Without this, a label like "Mobile Developer" misses
# the exact-match lookup and the role silently bypasses the filter.
ROLE_ALIASES: dict[str, str] = {
    "mobile": "Mobile",
    "mobile developer": "Mobile",
    "mobile engineer": "Mobile",
    "ios": "Mobile",
    "ios developer": "Mobile",
    "ios engineer": "Mobile",
    "android": "Mobile",
    "android developer": "Mobile",
    "android engineer": "Mobile",
    "datascientist": "DataScientist",
    "data scientist": "DataScientist",
    "ml engineer": "DataScientist",
    "machine learning engineer": "DataScientist",
    "ai engineer": "DataScientist",
    "data engineer": "DataScientist",
    "devops": "DevOps",
    "devops engineer": "DevOps",
    "sre": "DevOps",
    "site reliability engineer": "DevOps",
    "infrastructure engineer": "DevOps",
    "platform engineer": "DevOps",
    "cloud engineer": "DevOps",
    "frontend": "Frontend",
    "front-end": "Frontend",
    "frontend developer": "Frontend",
    "frontend engineer": "Frontend",
    "front-end developer": "Frontend",
    "front-end engineer": "Frontend",
    "ui engineer": "Frontend",
    "ui developer": "Frontend",
    "web developer": "Frontend",
}


def canonical_role(role: str) -> str | None:

    if not role:
        return None

    if role in ROLE_REQUIRED_KEYWORDS:
        return role

    norm = role.strip().lower()
    if norm in ROLE_ALIASES:
        return ROLE_ALIASES[norm]

    for alias in sorted(ROLE_ALIASES, key=len, reverse=True):
        if alias in norm:
            return ROLE_ALIASES[alias]

    return None


@lru_cache(maxsize=None)
def _keyword_pattern(keywords: tuple[str, ...]) -> "re.Pattern[str]":

    alternation = "|".join(re.escape(k) for k in keywords)
    return re.compile(rf"(?<!\w)(?:{alternation})(?!\w)", re.IGNORECASE)


def _keyword_in_description(description: str, keywords: list[str]) -> bool:
    return bool(_keyword_pattern(tuple(keywords)).search(description))


def extract(raw_text: str) -> dict | None:

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    start = raw_text.find("{")
    end   = raw_text.rfind("}") + 1
    if start != -1 and end > start:
        try:
            return json.loads(raw_text[start:end])
        except json.JSONDecodeError:
            pass

    return None


def validate(blueprint: dict) -> None:

    for field in REQUIRED_FIELDS:
        if field not in blueprint:
            sys.exit(
                f"\n[ERROR] Missing field '{field}' in LLM response.\n"
                "Try running again — LLMs can be inconsistent.\n"
            )


def extract_domain(blueprint: dict) -> str:

    from team_formation.domain_affinity import KNOWN_DOMAINS

    raw = blueprint.get("domain")
    if not raw or raw == "null":
        return ""

    domain = str(raw).strip().lower()
    if domain not in KNOWN_DOMAINS:
        print(
            f"  [WARN] LLM returned unknown domain '{raw}' — ignoring.\n"
            f"         Known domains: {sorted(KNOWN_DOMAINS)}"
        )
        return ""

    return domain


def filter_hallucinated_roles(blueprint: dict, project_description: str) -> dict:

    filtered_roles = []

    for entry in blueprint.get("roles", []):
        role = entry.get("role", "")
        canonical = canonical_role(role)
        required_keywords = ROLE_REQUIRED_KEYWORDS.get(canonical) if canonical else None

        if required_keywords and not _keyword_in_description(
            project_description, required_keywords
        ):
            print(
                f"  [WARN] Dropping '{role}' — not justified by the project description.\n"
                f"         (None of these keywords found: {required_keywords})"
            )
        else:
            filtered_roles.append(entry)

    blueprint["roles"] = filtered_roles
    blueprint["team_size"] = sum(r.get("count", 0) for r in filtered_roles)
    return blueprint


def parse(
    raw_text: str,
    project_description: str = "",
    debug: bool = False,
    filter_roles: bool | None = None,
) -> dict:

    if debug:
        print("\n-- Raw LLM output ------------------------------------------")
        print(raw_text)
        print("------------------------------------------------------------\n")

    blueprint = extract(raw_text)

    if not blueprint:
        print("\n[ERROR] Could not parse LLM response as JSON.")
        print("Raw response:")
        print(raw_text)
        sys.exit(1)

    validate(blueprint)

    if filter_roles is None:
        filter_roles = _role_filter_enabled()

    if filter_roles and project_description:
        blueprint = filter_hallucinated_roles(blueprint, project_description)
    elif not filter_roles:
        print("  [INFO] Role filtering disabled — keeping all LLM-suggested roles.")

    blueprint["domain"] = extract_domain(blueprint)

    return blueprint