

import json
import os
from typing import Optional

from .models import Developer, ROLES


def load_pool_from_features(features_dir: str) -> list[Developer]:

    import pickle
    import pandas as pd

    model_candidates = [
        "models/technical_roles_model_v6.pkl",
        "models/technical_roles_model_v5.pkl",
        "models/technical_roles_model_v3.pkl",
        "models/technical_roles_model_improved.pkl",
    ]
    model_path = next((p for p in model_candidates if os.path.exists(p)), None)
    if not model_path:
        raise FileNotFoundError(
            "No model file found. Expected models/technical_roles_model_v3.pkl"
        )

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    clf       = bundle["model"]
    feat_cols = bundle["feature_cols"]
    roles     = bundle["roles"]

    pool = []
    for fname in sorted(os.listdir(features_dir)):
        if not fname.endswith("_features.json"):
            continue
        login = fname.replace("_features.json", "")
        with open(os.path.join(features_dir, fname)) as f:
            raw = json.load(f)

        domain_scores = raw.pop("domain_scores", {})

        row = {col: float(raw.get(col, 0)) for col in feat_cols}
        df  = pd.DataFrame([row], columns=feat_cols).fillna(0)
        X   = df.values

        probs_raw = clf.predict_proba(X)
        if isinstance(probs_raw, list):
            probs = {r: round(float(probs_raw[i][0][1]), 4) for i, r in enumerate(roles)}
        else:
            probs = {r: round(float(probs_raw[0][i]), 4) for i, r in enumerate(roles)}

        features = {k: v for k, v in raw.items() if v and v != 0}
        if domain_scores:
            features["domain_scores"] = domain_scores

        pool.append(Developer(name=login, probs=probs, features=features))

        domain_hint = ""
        if domain_scores:
            top = max(domain_scores, key=domain_scores.get)
            domain_hint = f"  [{top}={domain_scores[top]:.2f}]"

        role_str = "  ".join(f"{r}={probs[r]:.0%}" for r in ROLES if probs[r] > 0.15)
        print(f"  @{login:<22} {role_str}{domain_hint}", flush=True)

    print(f"\nPool: {len(pool)} developers loaded.\n", flush=True)
    return pool


def pool_from_probs(data: list[dict]) -> list[Developer]:

    pool = []
    for item in data:
        name     = item.get("name") or item.get("login") or "unknown"
        probs    = {role: float(item.get("probs", {}).get(role, 0.0)) for role in ROLES}
        features = item.get("features", {})
        pool.append(Developer(name=name, probs=probs, features=features))
    return pool