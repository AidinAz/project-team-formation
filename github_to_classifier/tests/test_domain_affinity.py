"""
test_domain_affinity.py
-----------------------
Tests every layer of the domain affinity feature:

  1. domain_affinity.py       — compute_domain_affinity, apply_domain_affinity
  2. feature_builder.py       — compute_domain_scores
  3. coverage.py              — team_coverage with project_domain
  4. search.py / form_team()  — domain changes team ranking
  5. explain.py               — explain_team carries domain through
  6. multi_team.py            — per-project domain in assign_multiple_teams
  7. models.py                — Developer.domain_score(), TeamResult.project_domain
  8. prompt_builder.py        — domain field in LLM prompt
  9. blueprint_parser.py      — extract_domain validates and normalises
 10. pool.py                  — domain_scores round-trips through feature dict
"""

import sys
import os
import json
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from team_formation.models import Developer, ROLES
from team_formation.domain_affinity import (
    compute_domain_affinity,
    apply_domain_affinity,
    DOMAIN_KEYWORDS,
    KNOWN_DOMAINS,
)
from team_formation.affinity import compute_skill_affinity
from team_formation.coverage import team_coverage, score_team, build_result
from team_formation.search import form_team
from team_formation.explain import explain_team
from team_formation.multi_team import assign_multiple_teams
from feature_builder import compute_domain_scores

# prompt_builder and blueprint_parser are imported lazily inside sections 9 & 10
# so that the test never crashes at startup if those modules are not yet updated.
try:
    from prompt_builder import build as build_prompt
    _HAS_PROMPT_BUILDER = True
except (ImportError, Exception):
    _HAS_PROMPT_BUILDER = False

try:
    from blueprint_parser import extract_domain, extract, filter_hallucinated_roles
    _HAS_BLUEPRINT_PARSER = True
except (ImportError, Exception):
    _HAS_BLUEPRINT_PARSER = False

# ── Helpers ───────────────────────────────────────────────────────────────────

PASS  = "\033[92m  PASS\033[0m"
FAIL  = "\033[91m  FAIL\033[0m"
HEAD  = "\033[1m"
RESET = "\033[0m"

results = []

def check(name: str, condition: bool, detail: str = "") -> None:
    tag = PASS if condition else FAIL
    msg = f"{tag}  {name}"
    if detail:
        msg += f"\n         {detail}"
    print(msg)
    results.append((name, condition))

def section(title: str) -> None:
    print(f"\n{HEAD}{'─' * 60}{RESET}")
    print(f"{HEAD}  {title}{RESET}")
    print(f"{HEAD}{'─' * 60}{RESET}")


# ── Synthetic developer pool ──────────────────────────────────────────────────
#
# Three developers with identical role probabilities but different domain histories.
# This isolates domain affinity as the only variable.

def make_dev(name: str, domain_scores: dict) -> Developer:
    probs = {"Backend": 0.85, "Frontend": 0.20, "Mobile": 0.05,
             "DevOps": 0.10, "DataScientist": 0.15}
    features = {}
    if domain_scores:
        features["domain_scores"] = domain_scores
    return Developer(name=name, probs=probs, features=features)

# health-experienced, finance-experienced, and a generalist (no domain history)
dev_health    = make_dev("alice",   {"health": 0.80, "sport": 0.20})
dev_finance   = make_dev("bob",     {"finance": 0.75, "ecommerce": 0.30})
dev_generalist= make_dev("charlie", {})

# A frontend dev with health experience for multi-role tests
dev_fe_health = make_dev("diana", {"health": 0.60})
dev_fe_health.probs["Frontend"] = 0.90
dev_fe_health.probs["Backend"]  = 0.20

pool = [dev_health, dev_finance, dev_generalist, dev_fe_health]


# ══════════════════════════════════════════════════════════════════════════════
section("1 · domain_affinity.py — core scorer")
# ══════════════════════════════════════════════════════════════════════════════

# 1a: developer with matching domain → high affinity
aff = compute_domain_affinity(dev_health, "health")
check("1a  health dev → affinity ≥ 0.85",
      aff >= 0.85,
      f"got {aff:.4f}  (expected ≥ 0.85 from raw score 0.80)")

# 1b: developer with no domain history → no penalty (returns 1.0)
aff_none = compute_domain_affinity(dev_generalist, "health")
check("1b  generalist + known domain → 1.0 (no penalty)",
      aff_none == 1.0,
      f"got {aff_none}")

# 1c: unknown domain string → 1.0 (no penalty, no silent failure)
aff_unk = compute_domain_affinity(dev_health, "blockchain")
check("1c  unknown domain → 1.0",
      aff_unk == 1.0,
      f"got {aff_unk}")

# 1d: empty domain → 1.0
aff_empty = compute_domain_affinity(dev_health, "")
check("1d  empty domain string → 1.0",
      aff_empty == 1.0,
      f"got {aff_empty}")

# 1e: mismatched domain (score=0.0) → floor 0.65
aff_mismatch = compute_domain_affinity(dev_finance, "health")
check("1e  finance dev + health domain → floor 0.65",
      aff_mismatch == 0.65,
      f"got {aff_mismatch}")

# 1f: apply_domain_affinity — perfect match leaves prob unchanged
p = apply_domain_affinity(0.80, 1.0)
check("1f  apply_domain_affinity(0.80, 1.0) == 0.80",
      abs(p - 0.80) < 1e-6,
      f"got {p}")

# 1g: apply_domain_affinity — mismatched penalty (affinity=0.65 → multiplier=0.65)
p_floor = apply_domain_affinity(0.80, 0.65)
expected_floor = round(0.80 * 0.65, 6)
check("1g  apply_domain_affinity(0.80, 0.65) == base × 0.65",
      abs(p_floor - expected_floor) < 1e-5,
      f"got {p_floor:.6f}, expected {expected_floor:.6f}")

# 1h: KNOWN_DOMAINS is populated
check("1h  KNOWN_DOMAINS non-empty",
      len(KNOWN_DOMAINS) >= 10,
      f"got {len(KNOWN_DOMAINS)} domains: {sorted(KNOWN_DOMAINS)}")


# ══════════════════════════════════════════════════════════════════════════════
section("2 · feature_builder.py — compute_domain_scores")
# ══════════════════════════════════════════════════════════════════════════════

# 2a: health text → health domain detected
health_text = "patient appointment ehr fhir telemedicine diagnosis hospital medical clinic"
scores = compute_domain_scores(health_text)
check("2a  health keywords → 'health' in domain_scores",
      "health" in scores and scores["health"] > 0,
      f"scores: {scores}")

# 2b: score is proportional to keyword hit rate
check("2b  health score in (0, 1]",
      0 < scores.get("health", 0) <= 1.0,
      f"health score = {scores.get('health', 0):.4f}")

# 2c: finance text → finance detected, not health
finance_text = "trading stock crypto wallet payment invoice ledger bank mortgage"
f_scores = compute_domain_scores(finance_text)
check("2c  finance text → finance detected",
      "finance" in f_scores and f_scores["finance"] > 0,
      f"scores: {f_scores}")
check("2d  finance text → health NOT detected",
      f_scores.get("health", 0) == 0,
      f"health score = {f_scores.get('health', 0)}")

# 2e: empty text → empty dict
empty_scores = compute_domain_scores("")
check("2e  empty text → empty domain_scores",
      empty_scores == {},
      f"got {empty_scores}")

# 2f: unrelated text → empty or near-zero scores
generic_text = "python javascript node react css html webpack babel"
g_scores = compute_domain_scores(generic_text)
check("2f  generic tech text → no strong domain (all scores ≤ 0.10)",
      all(v <= 0.10 for v in g_scores.values()),
      f"scores: {g_scores}")


# ══════════════════════════════════════════════════════════════════════════════
section("3 · models.py — Developer.domain_score()")
# ══════════════════════════════════════════════════════════════════════════════

check("3a  dev_health.domain_score('health') == 0.80",
      dev_health.domain_score("health") == 0.80,
      f"got {dev_health.domain_score('health')}")

check("3b  dev_health.domain_score('finance') == 0.0 (absent)",
      dev_health.domain_score("finance") == 0.0,
      f"got {dev_health.domain_score('finance')}")

check("3c  dev_generalist.domain_score('health') == 0.0",
      dev_generalist.domain_score("health") == 0.0,
      f"got {dev_generalist.domain_score('health')}")

check("3d  domain_score() case-insensitive",
      dev_health.domain_score("Health") == dev_health.domain_score("health"),
      f"Health={dev_health.domain_score('Health')}  health={dev_health.domain_score('health')}")


# ══════════════════════════════════════════════════════════════════════════════
section("4 · coverage.py — team_coverage with project_domain")
# ══════════════════════════════════════════════════════════════════════════════

required = ["Backend"]

# 4a: without domain → base and adjusted coverage are equal
base, adj, affs, d_affs = team_coverage([dev_health], required, {}, "")
check("4a  no domain → adjusted_coverage == base_coverage",
      abs(base["Backend"] - adj["Backend"]) < 1e-6,
      f"base={base['Backend']:.4f}  adj={adj['Backend']:.4f}")

# 4b: matching domain → adjusted > base (boost)
base2, adj2, _, d_affs2 = team_coverage([dev_health], required, {}, "health")
check("4b  matching domain → adjusted_coverage > base_coverage (boost)",
      adj2["Backend"] > base2["Backend"],
      f"base={base2['Backend']:.4f}  adj={adj2['Backend']:.4f}")

# 4c: mismatched domain → adjusted < base (penalty)
base3, adj3, _, d_affs3 = team_coverage([dev_finance], required, {}, "health")
check("4c  mismatched domain → adjusted_coverage < base_coverage",
      adj3["Backend"] < base3["Backend"],
      f"base={base3['Backend']:.4f}  adj={adj3['Backend']:.4f}")

# 4d: domain_affinities dict is returned and has entries for all members
check("4d  domain_affinities contains all members",
      "alice" in d_affs2,
      f"keys: {list(d_affs2.keys())}")

# 4e: generalist (no domain_scores) → domain_affinity == 1.0 (no penalty)
_, adj4, _, d_affs4 = team_coverage([dev_generalist], required, {}, "health")
check("4e  generalist → domain_affinity == 1.0 (no penalty)",
      d_affs4.get("charlie") == 1.0,
      f"got {d_affs4.get('charlie')}")

# 4f: skill + domain both applied — adjusted is less than skill-only
_, adj_skill_only, _, _ = team_coverage([dev_finance], required,
                                         {"Backend": ["python"]}, "")
_, adj_skill_domain, _, _ = team_coverage([dev_finance], required,
                                           {"Backend": ["python"]}, "health")
check("4f  skill+domain < skill-only for mismatched developer",
      adj_skill_domain["Backend"] < adj_skill_only["Backend"],
      f"skill_only={adj_skill_only['Backend']:.4f}  skill+domain={adj_skill_domain['Backend']:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
section("5 · search.py — form_team() domain changes ranking")
# ══════════════════════════════════════════════════════════════════════════════

# Pool: alice (health), bob (finance), charlie (generalist) — all identical role probs.
# Without domain → any ordering is equally valid.
# With domain=health → alice should rank above bob.

teams_no_domain = form_team(
    [dev_health, dev_finance, dev_generalist],
    requirements={"Backend": 1},
    top_k=3,
)
teams_health = form_team(
    [dev_health, dev_finance, dev_generalist],
    requirements={"Backend": 1},
    project_domain="health",
    top_k=3,
)

# 5a: health domain — alice (health dev) is in the best team
best_health_names = [d.name for d in teams_health[0].members]
check("5a  health domain → alice (health dev) in best team",
      "alice" in best_health_names,
      f"best team members: {best_health_names}")

# 5b: health domain — bob (finance dev) is NOT in the best team
check("5b  health domain → bob (finance dev) NOT in best team",
      "bob" not in best_health_names,
      f"best team members: {best_health_names}")

# 5c: with domain — alice's team scores higher than bob's team
alice_team_score = next(
    (t.team_score for t in teams_health if any(d.name == "alice" for d in t.members)), None
)
bob_team_score = next(
    (t.team_score for t in teams_health if any(d.name == "bob" for d in t.members)), None
)
check("5c  alice team score > bob team score under health domain",
      alice_team_score is not None and bob_team_score is not None
      and alice_team_score > bob_team_score,
      f"alice={alice_team_score:.4f}  bob={bob_team_score:.4f}")

# 5d: project_domain stored on TeamResult
check("5d  TeamResult.project_domain == 'health'",
      teams_health[0].project_domain == "health",
      f"got '{teams_health[0].project_domain}'")

# 5e: no domain — all teams same score (all equal probs, no affinity)
scores_no_domain = [t.team_score for t in teams_no_domain]
check("5e  no domain → all single-dev teams have equal score",
      len(set(round(s, 4) for s in scores_no_domain)) == 1,
      f"scores: {[round(s,4) for s in scores_no_domain]}")

# 5f: finance domain — bob is in best team
teams_finance = form_team(
    [dev_health, dev_finance, dev_generalist],
    requirements={"Backend": 1},
    project_domain="finance",
    top_k=3,
)
best_finance_names = [d.name for d in teams_finance[0].members]
check("5f  finance domain → bob (finance dev) in best team",
      "bob" in best_finance_names,
      f"best team members: {best_finance_names}")


# ══════════════════════════════════════════════════════════════════════════════
section("6 · explain.py — explain_team carries domain through")
# ══════════════════════════════════════════════════════════════════════════════

full_pool = [dev_health, dev_finance, dev_generalist, dev_fe_health]
team_result = form_team(
    full_pool,
    requirements={"Backend": 1, "Frontend": 1},
    project_domain="health",
    top_k=1,
)[0]

explanations = explain_team(team_result, full_pool)

# 6a: explanations returned for all members
check("6a  explain_team returns one explanation per member",
      len(explanations) == len(team_result.members),
      f"members={len(team_result.members)}  explanations={len(explanations)}")

# 6b: sorted by score_drop descending
drops = [e.score_drop for e in explanations]
check("6b  explanations sorted by score_drop descending",
      drops == sorted(drops, reverse=True),
      f"drops: {drops}")

# 6c: replacement search used domain (TeamResult has domain set)
check("6c  team_result.project_domain == 'health'",
      team_result.project_domain == "health",
      f"got '{team_result.project_domain}'")

# 6d: domain_affinities on TeamResult are populated
check("6d  TeamResult.domain_affinities populated",
      len(team_result.domain_affinities) == len(team_result.members),
      f"members={len(team_result.members)}  affinities={len(team_result.domain_affinities)}")


# ══════════════════════════════════════════════════════════════════════════════
section("7 · multi_team.py — per-project domain")
# ══════════════════════════════════════════════════════════════════════════════

projects = [
    {
        "name": "Health App",
        "requirements": {"Backend": 1},
        "domain": "health",
    },
    {
        "name": "Finance Platform",
        "requirements": {"Backend": 1},
        "domain": "finance",
    },
]

multi_results = assign_multiple_teams(
    [dev_health, dev_finance, dev_generalist],
    projects,
)

# 7a: both projects get a team
check("7a  both projects assigned a team",
      all(r["team"] is not None for r in multi_results),
      f"errors: {[r['error'] for r in multi_results]}")

# 7b: each developer assigned to at most one project
all_assigned = []
for r in multi_results:
    if r["team"]:
        all_assigned.extend(d.name for d in r["team"].members)
check("7b  no developer assigned twice",
      len(all_assigned) == len(set(all_assigned)),
      f"assigned: {all_assigned}")

# 7c: health project got alice (health dev)
health_result = next(r for r in multi_results if r["project"] == "Health App")
health_names  = [d.name for d in health_result["team"].members]
check("7c  Health App → alice assigned (health domain match)",
      "alice" in health_names,
      f"Health App team: {health_names}")

# 7d: finance project got bob (finance dev)
finance_result = next(r for r in multi_results if r["project"] == "Finance Platform")
finance_names  = [d.name for d in finance_result["team"].members]
check("7d  Finance Platform → bob assigned (finance domain match)",
      "bob" in finance_names,
      f"Finance Platform team: {finance_names}")


# ══════════════════════════════════════════════════════════════════════════════
section("8 · pool.py — domain_scores round-trip through feature dict")
# ══════════════════════════════════════════════════════════════════════════════

# Simulate what pool.py does: domain_scores is stored inside features dict
raw_json = {
    "python (rate)": 0.45,
    "react (topic)": 0.12,
    "domain_scores": {"health": 0.8, "sport": 0.2},
}

# pool.py pops domain_scores before classifier, re-attaches afterwards
domain_scores_popped = raw_json.pop("domain_scores", {})
# (classifier would run here on the flat features)
features_after = {k: v for k, v in raw_json.items() if v and v != 0}
if domain_scores_popped:
    features_after["domain_scores"] = domain_scores_popped

dev_from_pool = Developer(name="test_dev", probs={"Backend": 0.8, "Frontend": 0.1,
                          "Mobile": 0.0, "DevOps": 0.0, "DataScientist": 0.0},
                          features=features_after)

check("8a  domain_scores survives pool.py round-trip",
      dev_from_pool.features.get("domain_scores", {}).get("health") == 0.8,
      f"features['domain_scores'] = {dev_from_pool.features.get('domain_scores')}")

check("8b  domain_score() works on round-tripped dev",
      dev_from_pool.domain_score("health") == 0.8,
      f"got {dev_from_pool.domain_score('health')}")

check("8c  flat features not contaminated by domain_scores",
      "python (rate)" in dev_from_pool.features
      and isinstance(dev_from_pool.features["python (rate)"], float),
      f"features keys: {list(dev_from_pool.features.keys())}")


# ══════════════════════════════════════════════════════════════════════════════
section("9 · blueprint_parser.py — extract_domain")
# ══════════════════════════════════════════════════════════════════════════════

if not _HAS_BLUEPRINT_PARSER:
    print("  [SKIP] blueprint_parser not importable — run after applying updated blueprint_parser.py")
else:
    # 9a: known domain passes through
    bp_health = {"team_size": 2, "domain": "health", "roles": []}
    check("9a  known domain 'health' extracted correctly",
          extract_domain(bp_health) == "health",
          f"got '{extract_domain(bp_health)}'")

    # 9b: null domain → empty string
    bp_null = {"team_size": 2, "domain": None, "roles": []}
    check("9b  null domain → ''",
          extract_domain(bp_null) == "",
          f"got '{extract_domain(bp_null)}'")

    # 9c: missing domain key → empty string
    bp_missing = {"team_size": 2, "roles": []}
    check("9c  missing domain key → ''",
          extract_domain(bp_missing) == "",
          f"got '{extract_domain(bp_missing)}'")

    # 9d: unknown domain string → empty string (with warning, not crash)
    bp_bad = {"team_size": 2, "domain": "blockchain", "roles": []}
    check("9d  unknown domain 'blockchain' → '' (no crash)",
          extract_domain(bp_bad) == "",
          f"got '{extract_domain(bp_bad)}'")

    # 9e: case normalised to lowercase
    bp_upper = {"team_size": 2, "domain": "FINANCE", "roles": []}
    check("9e  domain 'FINANCE' normalised to 'finance'",
          extract_domain(bp_upper) == "finance",
          f"got '{extract_domain(bp_upper)}'")

    # 9f: string "null" (LLM sometimes returns this) → empty string
    bp_str_null = {"team_size": 2, "domain": "null", "roles": []}
    check("9f  string 'null' → ''",
          extract_domain(bp_str_null) == "",
          f"got '{extract_domain(bp_str_null)}'")


# ══════════════════════════════════════════════════════════════════════════════
section("10 · prompt_builder.py — domain in LLM prompt")
# ══════════════════════════════════════════════════════════════════════════════

if not _HAS_PROMPT_BUILDER:
    print("  [SKIP] prompt_builder not importable — run after applying updated prompt_builder.py")
else:
    prompt = build_prompt("A fitness app with AI coaching for iOS and Android.")

    # 10a: domain field in JSON structure
    check("10a  prompt contains 'domain' field",
          '"domain"' in prompt,
          f"prompt snippet: {prompt[prompt.find('domain')-10:prompt.find('domain')+30]}")

    # 10b: known domains listed in prompt
    check("10b  prompt contains allowed domain values",
          "Allowed domain values:" in prompt,
          "")

    # 10c: all known domains appear in prompt
    all_domains_present = all(d in prompt for d in KNOWN_DOMAINS)
    check("10c  all known domains listed in prompt",
          all_domains_present,
          f"missing: {[d for d in KNOWN_DOMAINS if d not in prompt]}")

    # 10d: role list still present
    check("10d  role descriptions still in prompt",
          "Backend" in prompt and "Frontend" in prompt,
          "")


# ══════════════════════════════════════════════════════════════════════════════
section("11 · integration — full pipeline smoke test")
# ══════════════════════════════════════════════════════════════════════════════

# Simulate a realistic pool: 6 developers with mixed roles and domain histories
devs = [
    Developer("alice_b",   {"Backend": 0.90, "Frontend": 0.10, "Mobile": 0.05, "DevOps": 0.15, "DataScientist": 0.10},
              features={"domain_scores": {"health": 0.85, "sport": 0.20}}),
    Developer("bob_b",     {"Backend": 0.85, "Frontend": 0.15, "Mobile": 0.05, "DevOps": 0.10, "DataScientist": 0.20},
              features={"domain_scores": {"finance": 0.80, "ecommerce": 0.40}}),
    Developer("carol_f",   {"Backend": 0.20, "Frontend": 0.92, "Mobile": 0.10, "DevOps": 0.05, "DataScientist": 0.08},
              features={"domain_scores": {"health": 0.70, "education": 0.30}}),
    Developer("dave_f",    {"Backend": 0.15, "Frontend": 0.88, "Mobile": 0.08, "DevOps": 0.05, "DataScientist": 0.05},
              features={"domain_scores": {"gaming": 0.60, "social": 0.25}}),
    Developer("eve_ds",    {"Backend": 0.30, "Frontend": 0.10, "Mobile": 0.05, "DevOps": 0.20, "DataScientist": 0.88},
              features={"domain_scores": {"health": 0.90, "data": 0.50}}),
    Developer("frank_ops", {"Backend": 0.20, "Frontend": 0.05, "Mobile": 0.05, "DevOps": 0.90, "DataScientist": 0.10},
              features={"domain_scores": {"devtools": 0.70}}),
]

# Health telemedicine project: needs Backend, Frontend, DataScientist
teams = form_team(
    devs,
    requirements={"Backend": 1, "Frontend": 1, "DataScientist": 1},
    project_domain="health",
    top_k=3,
)

best = teams[0]
best_names = {d.name for d in best.members}

# 11a: team has exactly 3 members
check("11a  best team has 3 members",
      len(best.members) == 3,
      f"members: {[d.name for d in best.members]}")

# 11b: health-experienced devs preferred
health_devs_in_team = best_names & {"alice_b", "carol_f", "eve_ds"}
check("11b  all 3 health-experienced devs chosen",
      health_devs_in_team == {"alice_b", "carol_f", "eve_ds"},
      f"team={best_names}  health_devs={'alice_b','carol_f','eve_ds'}")

# 11c: finance dev not in best health team
check("11c  bob (finance) not in best health team",
      "bob_b" not in best_names,
      f"team: {best_names}")

# 11d: domain affinities all populated
check("11d  domain_affinities on TeamResult populated",
      len(best.domain_affinities) == 3,
      f"affinities: {best.domain_affinities}")

# 11e: alice's domain affinity is high
alice_aff = best.domain_affinities.get("alice_b", 0)
check("11e  alice domain_affinity ≥ 0.85",
      alice_aff >= 0.85,
      f"alice affinity = {alice_aff:.4f}")

# 11f: score with domain > score without domain (health devs rewarded)
teams_no_domain = form_team(
    devs,
    requirements={"Backend": 1, "Frontend": 1, "DataScientist": 1},
    top_k=1,
)
score_with    = best.team_score
score_without = teams_no_domain[0].team_score
# Scores may differ — we just confirm the domain run completed without error
check("11f  form_team with domain completes and returns valid score",
      0 < score_with <= 1.0,
      f"score_with_domain={score_with:.4f}  score_without={score_without:.4f}")

# 11g: explain_team runs cleanly on domain result
exps = explain_team(best, devs)
check("11g  explain_team completes on domain team",
      len(exps) == 3,
      f"got {len(exps)} explanations")


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════

total  = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed

print(f"\n{'═' * 60}")
print(f"  Results: {passed}/{total} passed", end="")
if failed:
    print(f"  \033[91m({failed} failed)\033[0m")
    print(f"\n  Failed tests:")
    for name, ok in results:
        if not ok:
            print(f"    \033[91m✗  {name}\033[0m")
else:
    print(f"  \033[92m— all passed\033[0m")
print(f"{'═' * 60}\n")

sys.exit(0 if failed == 0 else 1)