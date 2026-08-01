

import sys
import pickle

import numpy as np
import pandas as pd


# ── MultiLabelEnsemble ────────────────────────────────────────────────────────

class MultiLabelEnsemble:

    def __init__(self, estimators: list, roles: list):
        self.estimators_ = estimators
        self.roles        = roles

    def predict_proba(self, X):
        return [est.predict_proba(X) for est in self.estimators_]

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.column_stack([p[:, 1] for p in probs])


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(path: str) -> dict:
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        sys.exit(
            f"\n[ERROR] Model file '{path}' not found.\n"
            "Run train_model.py first to generate the model.\n"
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dep_density(features: dict) -> float:

    return sum(
        float(v) for k, v in features.items()
        if k.endswith("(dep.)") and float(v) > 0
    )


def _fget(features: dict, key: str) -> float:
    """Safe float get from features dict."""
    return float(features.get(key, 0) or 0)


# ── Signal definitions ────────────────────────────────────────────────────────

# Framework topics — present when you work WITH or ON a specific framework
FRAMEWORK_TOPICS = [
    "rails (topic)", "django (topic)", "flask (topic)",
    "spring (topic)", "laravel (topic)", "express (topic)",
    "phoenix (topic)", "sinatra (topic)", "fastapi (topic)",
]

# Backend language signals
BACKEND_LANG_RATE = [
    "Python (rate)", "Ruby (rate)", "Java (rate)", "Go (rate)",
    "Rust (rate)", "PHP (rate)", "Elixir (rate)", "Scala (rate)",
    "Kotlin (rate)", "C# (rate)",
]
BACKEND_LANG_AUTHOR = [
    "Python (author)", "Ruby (author)", "Java (author)", "Go (author)",
    "PHP (author)", "Elixir (author)",
]

# Canonical framework deps — strong signal someone builds web apps
BACKEND_FRAMEWORK_DEPS = [
    "django (dep.)", "flask (dep.)", "fastapi (dep.)",
    "rails_12factor (dep.)", "rack (dep.)", "sinatra (dep.)",
    "spring (dep.)", "hibernate-orm (dep.)",
    "express-graphql (dep.)", "laravel-mix (dep.)",
    "mongoose (dep.)", "sequelize (dep.)", "typeorm (dep.)",
    "sqlalchemy (dep.)", "psycopg2 (dep.)", "node-postgres (dep.)",
    "mysql (dep.)", "resteasy (dep.)",
]

# Node.js / server-side deps — weaker backend signal, used for full-stack recovery
NODE_SERVER_DEPS = [
    "dotenv (dep.)", "node-fetch (dep.)", "node-mongodb-native (dep.)",
    "nodemon (dep.)", "body-parser (dep.)", "cors (dep.)",
    "socket.io (dep.)", "connect (dep.)", "helmet (dep.)",
    "node-cron (dep.)", "winston (dep.)", "multer (dep.)",
]

# Backend app topics — signal web application development intent
BACKEND_APP_TOPICS = [
    "backend (topic)", "api (topic)", "rest (topic)",
    "server (topic)", "database (topic)", "authentication (topic)",
    "microservices (topic)", "mongodb (topic)", "node (topic)",
]

# DevOps signals
DEVOPS_TOPICS = [
    "docker (topic)", "kubernetes (topic)", "terraform (topic)",
    "ansible (topic)", "ci (topic)", "devops (topic)",
    "cloud (topic)", "aws (topic)", "automation (topic)",
]
DEVOPS_LANGS = [
    "Shell (rate)", "HCL (rate)", "Go (rate)", "Shell (author)",
]

# Mobile signals
MOBILE_DEP_SIGNALS = [
    "react-native (dep.)", "react-navigation (dep.)",
    "react-native-screens (dep.)", "react-native-gesture-handler (dep.)",
    "react-native-reanimated (dep.)",
    "org.jetbrains.kotlin:kotlin-maven-plugin (dep.)",
    "NativeBase (dep.)", "capacitor (dep.)",
]
MOBILE_TOPIC_SIGNALS = [
    "ios (topic)", "android (topic)", "swift (topic)",
    "kotlin (topic)", "flutter (topic)", "mobile (topic)",
    "react-native (topic)",
]
MOBILE_LANG_RATE   = ["Swift (rate)", "Objective-C (rate)", "Kotlin (rate)", "Dart (rate)"]
MOBILE_LANG_AUTHOR = ["Swift (author)", "Objective-C (author)", "Kotlin (author)", "Dart (author)"]
MOBILE_LANG_TOTAL  = ["Kotlin (total)", "Swift (total)", "Dart (total)"]

# Kept for reinstatement of Fix 4 / Fix 8 if needed after testing
_LANGUAGE_IDENTITY_TOPICS = [
    "golang (topic)",
    "python (topic)",
    "language (topic)",
    "linux (topic)",
]
_SYSTEMS_LANGS = ["C (rate)", "Go (rate)"]
_GO_CLI_INFRA_TOPICS = [
    "cli (topic)", "management (topic)", "kubernetes (topic)",
    "docker (topic)", "terraform (topic)", "automation (topic)",
    "tool (topic)", "tools (topic)", "generator (topic)",
]


# ── Inference ─────────────────────────────────────────────────────────────────

def classify(features: dict, model_bundle: dict) -> tuple[list[str], dict[str, float]]:
    clf        = model_bundle["model"]
    feat_cols  = model_bundle["feature_cols"]
    roles      = model_bundle["roles"]
    thresholds = model_bundle["thresholds"]

    df = pd.DataFrame([features], columns=feat_cols)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)
    X  = df.values

    probs_raw = clf.predict_proba(X)

    if isinstance(probs_raw, list):
        probs = {role: round(float(probs_raw[i][0][1]), 4) for i, role in enumerate(roles)}
    else:
        probs = {role: round(float(probs_raw[0][i]), 4) for i, role in enumerate(roles)}


    thresholds = dict(thresholds)
    thresholds["Mobile"] = 0.20
    thresholds["DevOps"] = 0.18

    # ── Precompute shared signals ─────────────────────────────────────────────
    dep_density = _dep_density(features)

    has_framework_topic = any(
        _fget(features, t) >= 0.10 for t in FRAMEWORK_TOPICS
    )
    has_backend_framework_dep = any(
        _fget(features, d) > 0 for d in BACKEND_FRAMEWORK_DEPS
    )
    has_backend_app_topic = any(
        _fget(features, t) >= 0.05 for t in BACKEND_APP_TOPICS
    )
    has_backend_lang = (
        any(_fget(features, l) >= 0.30 for l in BACKEND_LANG_RATE)
        or any(_fget(features, l) >= 500 for l in BACKEND_LANG_AUTHOR)
    )
    has_node_server_dep = any(
        _fget(features, d) > 0 for d in NODE_SERVER_DEPS
    )

    # ── Fix 3: Mobile suppression (PERMANENT) ────────────────────────────────
    # Keep forever — structural tree ensemble issue on sparse multi-label data.
    if "Mobile" in probs:
        has_dep   = any(_fget(features, s) > 0      for s in MOBILE_DEP_SIGNALS)
        has_topic = any(_fget(features, s) >= 0.05  for s in MOBILE_TOPIC_SIGNALS)
        has_lang  = (
            any(_fget(features, s) >= 0.02  for s in MOBILE_LANG_RATE)
            or any(_fget(features, s) >= 100 for s in MOBILE_LANG_AUTHOR)
            or any(_fget(features, s) >= 200 for s in MOBILE_LANG_TOTAL)
        )
        groups_hit = sum([has_dep, has_topic, has_lang])
        if groups_hit == 0:
            probs["Mobile"] = round(probs["Mobile"] * 0.05, 4)
        elif groups_hit == 1:
            probs["Mobile"] = round(probs["Mobile"] * 0.15, 4)

    if "Frontend" in probs and "Backend" in probs:
        frontend_predicted = probs["Frontend"] >= thresholds.get("Frontend", 0.49)
        backend_close_fs   = 0.08 <= probs["Backend"] < thresholds["Backend"]
        has_js_lang = (
            _fget(features, "JavaScript (author)") >= 200
            or _fget(features, "TypeScript (author)") >= 200
        )
        has_backend_signal = (
            has_backend_framework_dep
            or (has_backend_app_topic and has_backend_lang)
            or (has_node_server_dep and has_js_lang)
        )
        if frontend_predicted and backend_close_fs and has_backend_signal:
            probs["Backend"] = round(thresholds["Backend"] + 0.01, 4)



    predicted = [r for r, p in probs.items() if p >= thresholds[r]]
    return predicted, probs