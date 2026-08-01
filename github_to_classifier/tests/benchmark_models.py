#!/usr/bin/env python3.11
"""
benchmark_models.py
-------------------
Find the best SAIA model for the blueprint-extraction step
(project description -> JSON blueprint: roles, counts, domain).

It runs a labelled set of project descriptions through each candidate model
several times, scores the output against gold labels, and prints a leaderboard
ranked by ACCURACY first, then by LATENCY (speed) as the tie-breaker.

Run from the github_to_classifier/ directory:

    python3.11 benchmark_models.py

Tune the two knobs below (CANDIDATE_MODELS, RUNS_PER_MODEL) as you like.
Results are also written to benchmark_results.json and benchmark_results.csv.
"""

import os
import sys
import csv
import json
import time
import statistics
import contextlib

from project_to_team import ollama_client
from project_to_team.__main__ import generate_blueprint
from team_formation.models import ROLES

try:
    from domain_affinity import KNOWN_DOMAINS  # type: ignore
except Exception:
    try:
        from team_formation.domain_affinity import KNOWN_DOMAINS  # type: ignore
    except Exception:
        KNOWN_DOMAINS = set()

# ── Knobs ──────────────────────────────────────────────────────────────────
# Models to benchmark. Comment out any you don't want; unavailable ones are
# skipped automatically. Set to None to test EVERY model the endpoint returns.
CANDIDATE_MODELS = [
    "meta-llama-3.1-8b-instruct",
    "qwen3-30b-a3b-instruct-2507",
    "openai-gpt-oss-120b",
    "mistral-large-3-675b-instruct-2512",
    "qwen3.5-397b-a17b",
]

RUNS_PER_MODEL = 3          # repeats per test case → measures consistency
ROLE_WEIGHT    = 0.6        # share of the score from covering expected roles
DOMAIN_WEIGHT  = 0.4        # share of the score from picking the right domain

# ── Labelled test set ────────────────────────────────────────────────────────
# expect_roles : roles that MUST appear (recall is measured against these)
# ok_domains   : any one of these counts as a correct domain
TEST_CASES = [
    {
        "description": "A mobile fitness app for iOS and Android with AI coaching "
                       "and a cloud backend for user accounts.",
        "expect_roles": {"Mobile", "Backend"},
        "ok_domains": {"sport", "health"},
    },
    {
        "description": "A fintech dashboard with a REST API, a React frontend, "
                       "and a fraud-detection ML model.",
        "expect_roles": {"Backend", "Frontend", "DataScientist"},
        "ok_domains": {"finance"},
    },
    {
        "description": "An e-commerce website with product catalog, checkout, "
                       "and Kubernetes-based deployment.",
        "expect_roles": {"Backend", "Frontend", "DevOps"},
        "ok_domains": {"ecommerce"},
    },
    {
        "description": "An online multiplayer game with real-time game servers, "
                       "matchmaking, and autoscaling infrastructure.",
        "expect_roles": {"Backend", "DevOps"},
        "ok_domains": {"gaming"},
    },
    {
        "description": "An online education platform with video lessons, a web app, "
                       "and a recommendation engine for courses.",
        "expect_roles": {"Frontend", "Backend", "DataScientist"},
        "ok_domains": {"education", "media"},
    },
    {
        "description": "An IoT home-security system with a mobile app, device "
                       "firmware backend, and anomaly detection on sensor data.",
        "expect_roles": {"Mobile", "Backend", "DataScientist"},
        "ok_domains": {"iot", "security"},
    },
]


@contextlib.contextmanager
def _quiet():
    """Silence the chatty prints from generate_blueprint / blueprint_parser."""
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


def structural_problems(bp: dict) -> list[str]:
    """Return list of structural issues; empty = well-formed blueprint."""
    problems = []
    roles = bp.get("roles")
    if not isinstance(roles, list) or not roles:
        return ["'roles' missing or not a non-empty list"]
    for i, e in enumerate(roles):
        if not isinstance(e, dict):
            problems.append(f"roles[{i}] not an object")
            continue
        if e.get("role") not in ROLES:
            problems.append(f"roles[{i}].role={e.get('role')!r} invalid")
        c = e.get("count")
        if not isinstance(c, int) or c < 1:
            problems.append(f"roles[{i}].count={c!r} not a positive int")
    dom = bp.get("domain", "")
    if dom and KNOWN_DOMAINS and dom.lower() not in KNOWN_DOMAINS:
        problems.append(f"domain {dom!r} unknown")
    return problems


def role_set(bp: dict) -> frozenset:
    return frozenset(
        e.get("role") for e in bp.get("roles", []) if isinstance(e, dict)
    )


def score_run(bp: dict, case: dict) -> tuple[float, bool, bool]:
    """
    Return (run_score in [0,1], valid_bool, domain_ok_bool).
    Invalid output scores 0.
    """
    if structural_problems(bp):
        return 0.0, False, False
    got = role_set(bp)
    expected = case["expect_roles"]
    recall = len(expected & got) / len(expected) if expected else 1.0
    domain_ok = bp.get("domain", "").lower() in case["ok_domains"]
    score = ROLE_WEIGHT * recall + DOMAIN_WEIGHT * (1.0 if domain_ok else 0.0)
    return score, True, domain_ok


def benchmark_model(model: str) -> dict:
    run_scores, latencies = [], []
    valid_runs = 0
    total_runs = 0
    domain_hits = 0
    stable_cases = 0

    for ci, case in enumerate(TEST_CASES, 1):
        case_role_sets = []
        case_scores = []
        for _ in range(RUNS_PER_MODEL):
            total_runs += 1
            t0 = time.perf_counter()
            try:
                with _quiet():
                    bp = generate_blueprint(case["description"], model=model, debug=False)
            except (SystemExit, Exception) as e:  # noqa: B014  (treat any failure as a 0-score run)
                dt = time.perf_counter() - t0
                run_scores.append(0.0); case_scores.append(0.0)
                latencies.append(dt)
                case_role_sets.append(frozenset())
                print(f"    case {ci}/{len(TEST_CASES)}: run errored "
                      f"({type(e).__name__}) {dt:.1f}s", flush=True)
                continue
            dt = time.perf_counter() - t0
            latencies.append(dt)
            s, valid, dom_ok = score_run(bp, case)
            run_scores.append(s); case_scores.append(s)
            valid_runs += int(valid)
            domain_hits += int(dom_ok)
            case_role_sets.append(role_set(bp))
        print(f"    case {ci}/{len(TEST_CASES)}: score={statistics.mean(case_scores):.2f} "
              f"avg {statistics.mean(latencies[-RUNS_PER_MODEL:]):.1f}s", flush=True)
        # consistency: did every run of this case yield the same role set?
        if len(set(case_role_sets)) == 1 and case_role_sets[0]:
            stable_cases += 1

    return {
        "model": model,
        "accuracy": round(statistics.mean(run_scores), 4) if run_scores else 0.0,
        "valid_rate": round(valid_runs / total_runs, 4) if total_runs else 0.0,
        "domain_rate": round(domain_hits / total_runs, 4) if total_runs else 0.0,
        "consistency": round(stable_cases / len(TEST_CASES), 4),
        "avg_latency_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "runs": total_runs,
    }


def main() -> None:
    ok, available = ollama_client.check_ollama()
    if not ok:
        sys.exit("[FATAL] Could not reach SAIA API. Check key/URL in config.py.")

    targets = CANDIDATE_MODELS if CANDIDATE_MODELS is not None else available
    to_test = [m for m in targets if m in available]
    skipped = [m for m in targets if m not in available]
    if skipped:
        print(f"[skip] not on endpoint: {skipped}")
    if not to_test:
        sys.exit("[FATAL] None of the candidate models are available.")

    print(f"Benchmarking {len(to_test)} models × {len(TEST_CASES)} cases "
          f"× {RUNS_PER_MODEL} runs each.\n")

    results = []
    for i, model in enumerate(to_test, 1):
        print(f"[{i}/{len(to_test)}] {model} …", flush=True)
        results.append(benchmark_model(model))

    # Rank: accuracy first (rounded so near-ties don't beat a faster model on
    # float noise), then lowest latency as the tie-breaker.
    results.sort(key=lambda r: (-round(r["accuracy"], 3), r["avg_latency_s"]))

    print("\n" + "=" * 92)
    print(f"{'rank':<5}{'model':<40}{'acc':>7}{'valid':>8}{'domain':>8}"
          f"{'consist':>9}{'lat(s)':>9}")
    print("-" * 92)
    for rank, r in enumerate(results, 1):
        print(f"{rank:<5}{r['model']:<40}{r['accuracy']:>7.3f}{r['valid_rate']:>8.2f}"
              f"{r['domain_rate']:>8.2f}{r['consistency']:>9.2f}{r['avg_latency_s']:>9.2f}")
    print("=" * 92)
    best = results[0]
    print(f"\nBEST: {best['model']}  "
          f"(accuracy={best['accuracy']:.3f}, latency={best['avg_latency_s']:.2f}s)")
    print("Set this as DEFAULT_MODEL in config.py to use it.\n")

    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("Saved: benchmark_results.json, benchmark_results.csv")


if __name__ == "__main__":
    main()
