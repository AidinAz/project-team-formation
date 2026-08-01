

import os
import csv
import json
import argparse
from collections import defaultdict, Counter

# ── Config ────────────────────────────────────────────────────────────────────

# Each role maps to a list of CSVs — multiple files per role supported.
# Library/tooling supplement CSVs are included alongside the originals.
INPUT_CSVS = {
    "Backend": [
        "./csvs/backend_profiles.csv",
        "./csvs/backend_library_profiles.csv",      # framework/library authors
        "./csvs/systems_backend_profiles.csv",      # Go/Rust/Java/Kotlin/C# backend devs
        "./csvs/ml_backend_profiles.csv",           # MLOps / ML pipeline engineers (v6)
        "./csvs/pure_python_backend_profiles.csv",  # Django/Flask devs without Docker (v6)
    ],
    "Frontend": [
        "./csvs/frontend_profiles.csv",
        "./csvs/frontend_tooling_profiles.csv",     # npm/CLI tooling authors
    ],
    "Mobile": [
        "./csvs/mobile_profiles.csv",
        "./csvs/mobile_library_profiles.csv",       # native Android/iOS library authors
    ],
    "DevOps": [
        "./csvs/devops_profiles.csv",
    ],
    "DataScientist": [
        "./csvs/ds_profiles.csv",
        "./csvs/llm_engineer_profiles.csv",         # LLM / AI engineers (v6)
    ],
}

ROLES = ["Backend", "Frontend", "Mobile", "DevOps", "DataScientist"]

# Per-role minimum signal categories needed for a secondary label (out of 4).
# Lowered for Backend/Frontend/Mobile to 3 so that library/tooling authors
# without framework deps can still receive secondary labels.
SECONDARY_MIN_SIGNALS = {
    "Backend":       3,   # lowered from 4 — library authors have sparse deps
    "Frontend":      4,   # lowered from 4 — tooling authors have sparse deps
    "Mobile":        3,   # unchanged — native library authors have sparse deps
    "DevOps":        3,   # unchanged — dep not required (config files, not packages)
    "DataScientist": 4,   # unchanged — Python ubiquitous, need full signal convergence
}

# Roles where dep signal must be one of the hits.
# Only DataScientist retains the hard dep requirement — DS deps (tensorflow,
# pandas, sklearn) are highly distinctive and rarely appear by accident.
# Backend/Frontend/Mobile library authors write frameworks, not applications,
# so they intentionally have no framework deps in their own repos.
DEP_REQUIRED_ROLES = {"DataScientist"}

# ── Secondary signal definitions ──────────────────────────────────────────────

SECONDARY_SIGNALS = {

    "Backend": {
        "lang": {
            # Application-level backend languages
            "Python (rate)", "Java (rate)", "Go (rate)", "Ruby (rate)",
            "PHP (rate)", "Rust (rate)", "C# (rate)", "Scala (rate)",
            "Kotlin (rate)", "Elixir (rate)",
            "Python (author)", "Java (author)", "Go (author)", "Ruby (author)",
            "Rust (author)",
            # Systems-level backend authors (antirez=C, bradfitz=Go)
            "C (rate)", "C++ (rate)",
        },
        "topic": {
            # Application-level signals
            "backend (topic)", "api (topic)", "rest (topic)",
            "microservices (topic)", "server (topic)", "django (topic)",
            "flask (topic)", "spring (topic)", "rails (topic)",
            "express (topic)", "nestjs (topic)", "graphql (topic)",
            "database (topic)", "authentication (topic)",
            # ML backend / MLOps signals (v6)
            "mlops (topic)", "model-serving (topic)", "ml-pipeline (topic)",
            "fastapi (topic)", "celery (topic)", "pipeline (topic)",
            "feature-store (topic)", "data-pipeline (topic)",
            # Library/framework author signals
            "library (topic)", "framework (topic)", "sdk (topic)",
            "http (topic)", "grpc (topic)", "middleware (topic)",
            "orm (topic)", "cache (topic)", "distributed (topic)",
            "open-source (topic)", "hacktoberfest (topic)",
            "cli (topic)", "tool (topic)", "utility (topic)",
        },
        "dep": {
            # Web frameworks (existing)
            "django (dep.)", "flask (dep.)", "fastapi (dep.)",
            "spring (dep.)", "rails_12factor (dep.)",
            "express-graphql (dep.)", "mongoose (dep.)",
            "sequelize (dep.)", "typeorm (dep.)", "sqlalchemy (dep.)",
            "psycopg2 (dep.)", "pymongo (dep.)",
            "node-postgres (dep.)", "mysql (dep.)", "hibernate-orm (dep.)",
            "rack (dep.)", "sinatra (dep.)", "puma (dep.)",
            "laravel-mix (dep.)", "resteasy (dep.)",
            # Modern API / serving (v6)
            "uvicorn (dep.)", "starlette (dep.)", "pydantic (dep.)",
            "aiohttp (dep.)", "httpx (dep.)", "grpcio (dep.)",
            # Async task queues (v6)
            "celery (dep.)", "redis (dep.)", "rq (dep.)",
            # MLOps / pipeline tools — Backend signal when NO ML lib present (v6)
            "mlflow (dep.)", "airflow (dep.)", "apache-airflow (dep.)",
            "prefect (dep.)", "dagster (dep.)", "dvc (dep.)",
            "bentoml (dep.)", "ray (dep.)", "ray-serve (dep.)",
            # Data engineering (v6)
            "pyspark (dep.)", "kafka-python (dep.)", "confluent-kafka (dep.)",
            "dbt-core (dep.)", "motor (dep.)", "elasticsearch (dep.)",
        },
        "bio": {
            "backend (Bio)", "api (Bio)", "server (Bio)",
        },
    },

    "Frontend": {
        "lang": {
            # Application and tooling languages
            "JavaScript (rate)", "TypeScript (rate)", "CSS (rate)",
            "HTML (rate)", "Vue (rate)",
            "JavaScript (author)", "TypeScript (author)",
            "CoffeeScript (rate)",
        },
        "topic": {
            # Application-level signals
            "frontend (topic)", "react (topic)", "vue (topic)",
            "angular (topic)", "javascript (topic)", "typescript (topic)",
            "css (topic)", "html (topic)", "webpack (topic)",
            "reactjs (topic)", "vuejs (topic)", "nextjs (topic)",
            "ui (topic)", "spa (topic)",
            # Tooling / npm author signals
            "npm (topic)", "npm-package (topic)", "nodejs (topic)",
            "node (topic)", "cli (topic)", "tooling (topic)",
            "bundler (topic)", "babel (topic)", "eslint (topic)",
            "library (topic)", "module (topic)", "plugin (topic)",
            "open-source (topic)", "hacktoberfest (topic)",
            "tool (topic)", "utility (topic)", "package (topic)",
        },
        "dep": {
            "react-router (dep.)", "vue-router (dep.)", "angular (dep.)",
            "webpack-cli (dep.)", "next.js (dep.)", "nuxt.js (dep.)",
            "bootstrap (dep.)", "tailwindcss (dep.)", "jquery (dep.)",
            "redux-thunk (dep.)", "axios (dep.)", "babel-loader (dep.)",
            "sass-loader (dep.)", "styled-components (dep.)",
        },
        "bio": {
            "frontend (Bio)", "react (Bio)", "css (Bio)",
            "javascript (Bio)", "ui (Bio)", "web (Bio)",
            # Tooling author bio signals
            "node (Bio)", "npm (Bio)", "open (Bio)",
        },
    },

    "Mobile": {
        "lang": {
            # Cross-platform
            "Swift (rate)", "Kotlin (rate)", "Dart (rate)",
            "Objective-C (rate)",
            "Swift (author)", "Kotlin (author)", "Dart (author)",
            # Native library authors — total file counts are reliable
            "Kotlin (total)", "Swift (total)", "Dart (total)",
            # Android Java
            "Java (total)",
            # Objective-C for iOS library authors
            "Objective-C (author)",
        },
        "topic": {
            # Platform topics
            "android (topic)", "ios (topic)", "flutter (topic)",
            "mobile (topic)", "kotlin (topic)", "swift (topic)",
            "react-native (topic)", "native (topic)",
            # Native library author topics
            "android-library (topic)", "ios-library (topic)",
            "jetpack (topic)", "jetpack-compose (topic)", "compose (topic)",
            "swiftui (topic)", "kotlin-multiplatform (topic)",
            "coroutines (topic)", "spm (topic)",
            "uikit (topic)", "retrofit (topic)",
            "open-source (topic)", "hacktoberfest (topic)",
        },
        "dep": {
            "react-native (dep.)", "react-navigation (dep.)",
            "react-native-screens (dep.)",
            "react-native-gesture-handler (dep.)",
            "react-native-reanimated (dep.)",
            "org.jetbrains.kotlin:kotlin-maven-plugin (dep.)",
            "NativeBase (dep.)", "capacitor (dep.)",
        },
        "bio": {
            "android (Bio)", "ios (Bio)", "mobile (Bio)",
            "kotlin (Bio)", "swift (Bio)",
        },
    },

    "DevOps": {
        "lang": {
            "Shell (rate)", "HCL (rate)", "Dockerfile (rate)",
            "Shell (author)", "Go (rate)", "Go (author)",
            "PowerShell (rate)",
        },
        "topic": {
            "docker (topic)", "kubernetes (topic)", "terraform (topic)",
            "ansible (topic)", "ci (topic)", "devops (topic)",
            "cloud (topic)", "aws (topic)", "automation (topic)",
            "jenkins (topic)", "linux (topic)", "shell (topic)",
            # Expanded infra / observability signals (v6)
            "monitoring (topic)", "observability (topic)",
            "prometheus (topic)", "grafana (topic)",
            "helm (topic)", "gitops (topic)", "argocd (topic)",
            "infrastructure (topic)", "platform-engineering (topic)",
        },
        "dep": {
            "capistrano (dep.)", "docker (dep.)",
            # Infra / monitoring tools now in vocab (v6)
            "kubernetes (dep.)", "ansible (dep.)",
            "prometheus-client (dep.)", "opentelemetry-sdk (dep.)",
        },
        "bio": {
            "devops (Bio)", "cloud (Bio)", "linux (Bio)",
        },
    },

    "DataScientist": {
        "lang": {
            "Python (rate)", "R (rate)", "Julia (rate)",
            "Jupyter Notebook (rate)", "Python (author)",
        },
        "topic": {
            "machine (topic)", "learning (topic)", "deep (topic)",
            "neural (topic)", "science (topic)", "classification (topic)",
            "tensorflow (topic)", "analysis (topic)", "visualization (topic)",
            "algorithms (topic)",
            # LLM / AI topics (v6)
            "llm (topic)", "rag (topic)", "genai (topic)",
            "embeddings (topic)", "transformers (topic)",
            "nlp (topic)", "llmops (topic)", "generative-ai (topic)",
            "large-language-model (topic)", "fine-tuning (topic)",
            "vector-database (topic)", "semantic-search (topic)",
        },
        "dep": {
            # Existing ML stack
            "tensorflow (dep.)", "keras (dep.)", "matplotlib (dep.)",
            "seaborn (dep.)", "scipy (dep.)", "numpy (dep.)",
            "pandas (dep.)", "nltk (dep.)", "jupyter (dep.)",
            "notebook (dep.)", "scikit-learn (dep.)", "Pillow (dep.)",
            # Deep learning (v6)
            "torch (dep.)", "torchvision (dep.)", "torchaudio (dep.)",
            # LLM / AI frameworks (v6)
            "langchain (dep.)", "langchain-core (dep.)",
            "langchain-community (dep.)", "langchain-openai (dep.)",
            "openai (dep.)", "anthropic (dep.)", "cohere (dep.)",
            "transformers (dep.)", "huggingface-hub (dep.)",
            "sentence-transformers (dep.)", "diffusers (dep.)",
            "accelerate (dep.)", "peft (dep.)", "trl (dep.)",
            # Vector databases (v6)
            "chromadb (dep.)", "pinecone-client (dep.)",
            "qdrant-client (dep.)", "faiss-cpu (dep.)", "faiss-gpu (dep.)",
            "weaviate-client (dep.)",
            # LLM serving (v6)
            "vllm (dep.)", "ctransformers (dep.)",
            "llama-index (dep.)", "llama-cpp-python (dep.)",
            "tiktoken (dep.)", "tokenizers (dep.)",
            # AutoML / experiment tracking (v6)
            "xgboost (dep.)", "lightgbm (dep.)", "catboost (dep.)",
            "optuna (dep.)", "wandb (dep.)", "mlflow (dep.)",
            # Demo / UI tools common in DS (v6)
            "gradio (dep.)", "streamlit (dep.)",
        },
        "bio": {
            "machine (Bio)", "science (Bio)", "scientist (Bio)",
            "learning (Bio)", "data (Bio)",
        },
    },
}


# ── Label assignment ──────────────────────────────────────────────────────────

def _hit_categories(features: dict, role: str) -> dict:
    """Returns which of the 4 signal categories are hit for a role."""
    hits = {}
    for category, feature_set in SECONDARY_SIGNALS[role].items():
        hits[category] = any(
            features.get(feat, 0) and float(features.get(feat, 0)) > 0
            for feat in feature_set
        )
    return hits


def _assign_labels(login: str, features: dict, primary_roles: set) -> dict:
    """
    Assign final multi-label ground truth for one developer.

    Primary roles  → always 1
    Secondary roles → 1 only if:
        - hit count >= SECONDARY_MIN_SIGNALS[role]
        - AND dep is hit (only for roles in DEP_REQUIRED_ROLES)
    """
    labels = {}
    for role in ROLES:
        if role in primary_roles:
            labels[role] = 1
            continue

        hits      = _hit_categories(features, role)
        hit_count = sum(hits.values())
        min_sigs  = SECONDARY_MIN_SIGNALS[role]

        if hit_count < min_sigs:
            labels[role] = 0
            continue

        if role in DEP_REQUIRED_ROLES and not hits.get("dep", False):
            labels[role] = 0
            continue

        labels[role] = 1

    return labels


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_source_map(input_dir: str) -> dict:
    """
    Returns {login: set_of_primary_roles} from all role CSVs.
    Supports multiple CSV files per role.
    """
    source_map = defaultdict(set)
    for role, fnames in INPUT_CSVS.items():
        for fname in fnames:
            path = os.path.join(input_dir, fname)
            if not os.path.exists(path):
                print(f"  [warn] {path} not found — skipping")
                continue
            with open(path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    login = row.get("login", "").strip()
                    if login:
                        source_map[login].add(role)
            print(f"  Loaded {path}")
    return source_map


def _build_feat_cols(features_dir: str, logins: list) -> list:
    """
    Derive ordered feature columns from all feature JSONs.
    Order matches processed_ground_truth_1.csv:
    (Bio) → (desc.) → (topic) → (name) → (rate) → (author) → (total) → (dep.)
    """
    all_keys = set()
    for login in logins:
        path = os.path.join(features_dir, f"{login}_features.json")
        if os.path.exists(path):
            with open(path) as f:
                all_keys.update(json.load(f).keys())

    suffix_order = [
        "(Bio)", "(desc.)", "(topic)", "(name)",
        "(rate)", "(author)", "(total)", "(dep.)",
    ]
    groups = {s: [] for s in suffix_order}
    for key in all_keys:
        for suffix in suffix_order:
            if key.endswith(suffix):
                groups[suffix].append(key)
                break

    ordered = []
    for suffix in suffix_order:
        ordered.extend(sorted(groups[suffix]))
    return ordered


# ── Main ──────────────────────────────────────────────────────────────────────

def build(features_dir: str, input_dir: str, output: str) -> None:

    print("\nLoading source CSVs …")
    source_map = _load_source_map(input_dir)
    print(f"  Unique logins across all CSVs: {len(source_map)}")

    print(f"\nScanning feature JSONs in {features_dir} …")
    available = {
        f.replace("_features.json", "")
        for f in os.listdir(features_dir)
        if f.endswith("_features.json")
    }
    print(f"  Feature JSONs found: {len(available)}")

    logins = sorted(source_map.keys() & available)
    print(f"  Logins with label + feature JSON: {len(logins)}")

    if not logins:
        print("\n[ERROR] No logins found with both a CSV entry and a feature JSON.")
        print("Make sure extract_features_batch.py has finished running first.")
        return

    print("\nBuilding feature column list …")
    feat_cols = _build_feat_cols(features_dir, logins)
    print(f"  Feature columns: {len(feat_cols)}")

    print("\nAssigning labels and building rows …")
    rows              = []
    label_counts      = Counter()
    secondary_counts  = Counter()
    multi_label_count = 0
    skipped           = 0

    for i, login in enumerate(logins, 1):
        feat_path = os.path.join(features_dir, f"{login}_features.json")
        try:
            with open(feat_path) as f:
                raw = json.load(f)
        except Exception as e:
            print(f"  [warn] Could not read {feat_path}: {e}")
            skipped += 1
            continue

        features = {}
        for k, v in raw.items():
            try:
                features[k] = float(v)
            except (TypeError, ValueError):
                features[k] = 0.0

        primary_roles = source_map[login]
        labels        = _assign_labels(login, features, primary_roles)

        for role in ROLES:
            if labels[role] == 1 and role not in primary_roles:
                secondary_counts[role] += 1

        row = {"login": login}
        row.update({col: features.get(col, 0) for col in feat_cols})
        for role in ROLES:
            row[role] = labels[role]
        rows.append(row)

        assigned = [r for r in ROLES if labels[r] == 1]
        for role in assigned:
            label_counts[role] += 1
        if len(assigned) > 1:
            multi_label_count += 1

        if i % 200 == 0:
            print(f"  {i}/{len(logins)} processed …", flush=True)

    print(f"\n  Rows built:    {len(rows)}")
    print(f"  Skipped:       {skipped}")
    print(f"  Multi-label:   {multi_label_count} ({multi_label_count/max(len(rows),1)*100:.1f}%)")

    # ── Write CSV ─────────────────────────────────────────────────
    # `login` is written as a bookkeeping column (developer id). It is not a
    # feature — downstream loaders (train_model.load_data) pull it out before
    # training and use it to keep a developer confined to a single CV fold.
    print(f"\nWriting {output} …")
    all_cols = ["login"] + feat_cols + ROLES
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Done. {len(rows)} rows × {len(all_cols)} columns")

    # ── Write label report ────────────────────────────────────────
    report_path = output.replace(".csv", "_label_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("LABEL ASSIGNMENT REPORT\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Total developers:     {len(rows)}\n")
        f.write(f"Skipped:              {skipped}\n")
        f.write(f"Multi-label rows:     {multi_label_count} "
                f"({multi_label_count/max(len(rows),1)*100:.1f}%)\n")
        f.write(f"Feature columns:      {len(feat_cols)}\n\n")
        f.write("Per-role secondary thresholds:\n")
        for role in ROLES:
            dep_req = "dep required" if role in DEP_REQUIRED_ROLES else "dep NOT required"
            f.write(f"  {role:<16} {SECONDARY_MIN_SIGNALS[role]}/4  ({dep_req})\n")
        f.write("\nLabel counts (primary + secondary):\n")
        for role in ROLES:
            total   = label_counts[role]
            sec     = secondary_counts[role]
            primary = total - sec
            pct     = total / max(len(rows), 1) * 100
            bar     = "█" * (total // 20)
            f.write(f"  {role:<16} {total:>5} ({pct:>5.1f}%)  "
                    f"primary={primary}  secondary={sec}  {bar}\n")

    # ── Print summary ─────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print("LABEL DISTRIBUTION")
    print(f"{'=' * 55}")
    print(f"{'Role':<16} {'Total':>6}  {'%':>6}  {'Secondary':>10}  Bar")
    print("-" * 55)
    for role in ROLES:
        total = label_counts[role]
        sec   = secondary_counts[role]
        pct   = total / max(len(rows), 1) * 100
        bar   = "█" * (total // 20)
        print(f"  {role:<14} {total:>6}  {pct:>5.1f}%  +{sec:>8} sec  {bar}")
    print(f"\n  Training CSV:  {output}")
    print(f"  Label report:  {report_path}")
    print("=" * 55)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Assign labels and build training CSV from feature JSONs."
    )
    parser.add_argument(
        "--features-dir", type=str, default="output_features",
        help="Directory containing *_features.json files (default: output_features)"
    )
    parser.add_argument(
        "--input-dir", type=str, default=".",
        help="Directory containing the role CSVs (default: current dir)"
    )
    parser.add_argument(
        "--output", type=str, default="training_data.csv",
        help="Output training CSV (default: training_data.csv)"
    )
    args = parser.parse_args()

    build(
        features_dir=args.features_dir,
        input_dir=args.input_dir,
        output=args.output,
    )