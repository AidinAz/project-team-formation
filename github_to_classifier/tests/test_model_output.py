#!/usr/bin/env python3.11
"""
test_model_output.py
--------------------
Quick check that the configured SAIA model returns a correct, parseable
team blueprint. Tests ONLY the LLM step (description → JSON blueprint),
so it needs no developer pool / feature files.

Run from the github_to_classifier/ directory:

    python3.11 test_model_output.py

It will:
  1. confirm the model in config.py is available on the SAIA endpoint,
  2. send a few sample project descriptions,
  3. print the raw LLM output and the parsed blueprint,
  4. validate the structure (roles, integer counts, known domain).
"""

import sys
import json

from project_to_team import ollama_client
from project_to_team.__main__ import generate_blueprint
from team_formation.models import ROLES
from config import DEFAULT_MODEL

try:
    from domain_affinity import KNOWN_DOMAINS  # type: ignore
except Exception:
    try:
        from team_formation.domain_affinity import KNOWN_DOMAINS  # type: ignore
    except Exception:
        KNOWN_DOMAINS = set()

# A few descriptions with a clear "expected shape" so you can eyeball correctness.
SAMPLES = [
    {
        "description": "A mobile fitness app for iOS and Android with AI coaching "
                       "and a cloud backend for user accounts.",
        "expect_roles": {"Mobile", "Backend"},          # should appear
        "expect_domain_hint": "sport/fitness or health",
    },
    {
        "description": "A fintech dashboard with a REST API, a React frontend, "
                       "and a fraud-detection ML model.",
        "expect_roles": {"Backend", "Frontend", "DataScientist"},
        "expect_domain_hint": "finance",
    },
    {
        "description": "An e-commerce website with product catalog, checkout, "
                       "and Kubernetes-based deployment.",
        "expect_roles": {"Backend", "Frontend", "DevOps"},
        "expect_domain_hint": "ecommerce/retail",
    },
]


def validate(blueprint: dict) -> list[str]:
    """Return a list of problems found; empty list = structurally correct."""
    problems = []

    roles = blueprint.get("roles")
    if not isinstance(roles, list) or not roles:
        problems.append("'roles' missing or not a non-empty list")
        return problems

    for i, entry in enumerate(roles):
        if not isinstance(entry, dict):
            problems.append(f"roles[{i}] is not an object")
            continue
        role = entry.get("role")
        count = entry.get("count")
        if role not in ROLES:
            problems.append(f"roles[{i}].role = {role!r} not in {ROLES}")
        if not isinstance(count, int) or count < 1:
            problems.append(f"roles[{i}].count = {count!r} is not a positive int")

    domain = blueprint.get("domain", "")
    if domain and KNOWN_DOMAINS and domain.lower() not in KNOWN_DOMAINS:
        problems.append(f"domain {domain!r} not in known domains {sorted(KNOWN_DOMAINS)}")

    return problems


def main() -> None:
    print(f"Configured model: {DEFAULT_MODEL}\n")

    ok, available = ollama_client.check_ollama()
    if not ok:
        sys.exit("[FAIL] Could not reach SAIA API. Check key/URL in config.py.")
    if DEFAULT_MODEL not in available:
        print(f"[WARN] {DEFAULT_MODEL!r} is NOT in the live catalog.")
        print(f"       Available: {available}")
        resolved = ollama_client.resolve_model(DEFAULT_MODEL, available)
        print(f"       Would fall back to: {resolved}\n")
    else:
        resolved = DEFAULT_MODEL
        print(f"[OK] Model is available on the endpoint.\n")

    passed = 0
    for n, sample in enumerate(SAMPLES, 1):
        print("=" * 70)
        print(f"TEST {n}: {sample['description']}")
        print(f"  expect roles ⊇ {sorted(sample['expect_roles'])}")
        print(f"  expect domain ~ {sample['expect_domain_hint']}")
        print("-" * 70)
        try:
            bp = generate_blueprint(sample["description"], model=resolved, debug=True)
        except SystemExit as e:
            print(f"[FAIL] model call errored: {e}")
            continue
        except Exception as e:
            print(f"[FAIL] unexpected error: {type(e).__name__}: {e}")
            continue

        print("\nParsed blueprint:")
        print(json.dumps(bp, indent=2))

        problems = validate(bp)
        got_roles = {r.get("role") for r in bp.get("roles", [])}
        missing = sample["expect_roles"] - got_roles

        if problems:
            print("\n[FAIL] structural problems:")
            for p in problems:
                print(f"   - {p}")
        elif missing:
            print(f"\n[WARN] structurally valid but missing expected roles: {sorted(missing)}")
            passed += 1
        else:
            print("\n[OK] structurally valid and covers expected roles.")
            passed += 1
        print()

    print("=" * 70)
    print(f"SUMMARY: {passed}/{len(SAMPLES)} samples produced a usable blueprint.")


if __name__ == "__main__":
    main()
