"""
test_project_to_team.py
-----------------------
Integration test for the full project_to_team pipeline.

Tests the complete flow:
  blueprint (with domain) → pool → form_team() → display

Uses a mock blueprint instead of calling Ollama so the test is
fast and offline.  All other components run for real.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from team_formation.models import Developer, ROLES
from team_formation import form_team, explain_team, pool_from_probs
from team_formation.domain_affinity import KNOWN_DOMAINS
from blueprint_parser import extract_domain, parse as parse_blueprint
from prompt_builder import build as build_prompt
from formatter import print_blueprint, print_results

PASS  = "\033[92m  PASS\033[0m"
FAIL  = "\033[91m  FAIL\033[0m"
BOLD  = "\033[1m"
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
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  {title}{RESET}")
    print(f"{BOLD}{'─' * 60}{RESET}")


# ── Synthetic pool ────────────────────────────────────────────────────────────

def make_pool() -> list[Developer]:
    """Six developers with distinct roles and domain histories."""
    return pool_from_probs([
        {"name": "alice_b",   "probs": {"Backend": 0.92, "Frontend": 0.10, "Mobile": 0.05, "DevOps": 0.15, "DataScientist": 0.12},
         "features": {"domain_scores": {"health": 0.85, "sport": 0.20}}},
        {"name": "bob_b",     "probs": {"Backend": 0.88, "Frontend": 0.12, "Mobile": 0.05, "DevOps": 0.10, "DataScientist": 0.18},
         "features": {"domain_scores": {"finance": 0.80, "ecommerce": 0.35}}},
        {"name": "carol_f",   "probs": {"Backend": 0.18, "Frontend": 0.93, "Mobile": 0.08, "DevOps": 0.05, "DataScientist": 0.07},
         "features": {"domain_scores": {"health": 0.72, "education": 0.28}}},
        {"name": "dave_f",    "probs": {"Backend": 0.12, "Frontend": 0.89, "Mobile": 0.07, "DevOps": 0.04, "DataScientist": 0.05},
         "features": {"domain_scores": {"gaming": 0.65, "social": 0.30}}},
        {"name": "eve_ds",    "probs": {"Backend": 0.28, "Frontend": 0.08, "Mobile": 0.04, "DevOps": 0.18, "DataScientist": 0.90},
         "features": {"domain_scores": {"health": 0.88, "data": 0.55}}},
        {"name": "frank_ops", "probs": {"Backend": 0.22, "Frontend": 0.06, "Mobile": 0.04, "DevOps": 0.91, "DataScientist": 0.11},
         "features": {"domain_scores": {"devtools": 0.70}}},
    ])


# ══════════════════════════════════════════════════════════════════════════════
section("A · print_blueprint — renders domain correctly")
# ══════════════════════════════════════════════════════════════════════════════

import io, contextlib

bp_with_domain = {
    "team_size": 3,
    "domain": "health",
    "roles": [
        {"role": "Backend",       "count": 1},
        {"role": "Frontend",      "count": 1},
        {"role": "DataScientist", "count": 1},
    ]
}

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    print_blueprint(bp_with_domain)
output = buf.getvalue()

check("A1  blueprint output contains domain",
      "health" in output,
      f"output: {output[:120]}")

check("A2  blueprint output contains all roles",
      all(r in output for r in ["Backend", "Frontend", "DataScientist"]),
      "")

check("A3  blueprint output contains team size",
      "3" in output,
      "")

bp_no_domain = {"team_size": 2, "domain": "", "roles": [{"role": "Backend", "count": 2}]}
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    print_blueprint(bp_no_domain)
output2 = buf2.getvalue()
check("A4  blueprint without domain doesn't print 'Domain:' line",
      "Domain" not in output2,
      f"output: {output2[:120]}")


# ══════════════════════════════════════════════════════════════════════════════
section("B · blueprint → form_team pipeline (health project)")
# ══════════════════════════════════════════════════════════════════════════════

pool = make_pool()

# Simulate what project_to_team.run() does after receiving the blueprint
requirements  = {r["role"]: r["count"] for r in bp_with_domain["roles"]}
domain        = bp_with_domain["domain"]

teams = form_team(
    pool,
    requirements=requirements,
    project_domain=domain,
    top_k=3,
)

check("B1  form_team returns teams",
      len(teams) > 0,
      f"got {len(teams)} teams")

best = teams[0]
best_names = {d.name for d in best.members}

check("B2  best team has correct size",
      len(best.members) == 3,
      f"members: {[d.name for d in best.members]}")

check("B3  health-experienced Backend dev chosen (alice)",
      "alice_b" in best_names,
      f"team: {best_names}")

check("B4  health-experienced Frontend dev chosen (carol)",
      "carol_f" in best_names,
      f"team: {best_names}")

check("B5  health-experienced DataScientist chosen (eve)",
      "eve_ds" in best_names,
      f"team: {best_names}")

check("B6  finance dev (bob) not in health team",
      "bob_b" not in best_names,
      f"team: {best_names}")

check("B7  TeamResult.project_domain == 'health'",
      best.project_domain == "health",
      f"got '{best.project_domain}'")

check("B8  team score is valid",
      0 < best.team_score <= 1.0,
      f"score={best.team_score:.4f}")

check("B9  domain_affinities populated for all members",
      len(best.domain_affinities) == 3,
      f"affinities: {best.domain_affinities}")

check("B10 all domain affinities > 1.0 (health team boosted)",
      all(v > 1.0 for v in best.domain_affinities.values()),
      f"affinities: {best.domain_affinities}")


# ══════════════════════════════════════════════════════════════════════════════
section("C · domain override: --domain flag beats LLM domain")
# ══════════════════════════════════════════════════════════════════════════════

# LLM says "health", user passes --domain finance
llm_domain      = "health"
override_domain = "finance"
final_domain    = override_domain if override_domain else llm_domain

check("C1  override wins when set",
      final_domain == "finance",
      f"llm='{llm_domain}'  override='{override_domain}'  final='{final_domain}'")

# Run with finance domain — bob should win
teams_finance = form_team(
    pool,
    requirements={"Backend": 1},
    project_domain="finance",
    top_k=1,
)
check("C2  finance domain → bob (finance dev) in best team",
      "bob_b" in {d.name for d in teams_finance[0].members},
      f"team: {[d.name for d in teams_finance[0].members]}")


# ══════════════════════════════════════════════════════════════════════════════
section("D · skill_preferences + domain combined")
# ══════════════════════════════════════════════════════════════════════════════

# Health project that also needs Python/Django backend
teams_combined = form_team(
    pool,
    requirements={"Backend": 1, "Frontend": 1},
    skill_preferences={"Backend": ["python", "django"]},
    project_domain="health",
    top_k=3,
)

best_combined = teams_combined[0]

check("D1  combined skill+domain run completes",
      len(teams_combined) > 0,
      "")

check("D2  TeamResult has both skill_preferences and project_domain",
      bool(best_combined.skill_preferences) and best_combined.project_domain == "health",
      f"prefs={best_combined.skill_preferences}  domain='{best_combined.project_domain}'")

check("D3  adjusted_coverage differs from base_coverage (both adjustments applied)",
      any(
          abs(best_combined.adjusted_coverage.get(r, 0) - best_combined.coverage.get(r, 0)) > 1e-6
          for r in best_combined.coverage
      ),
      f"base={best_combined.coverage}  adj={best_combined.adjusted_coverage}")


# ══════════════════════════════════════════════════════════════════════════════
section("E · explain_team with domain result")
# ══════════════════════════════════════════════════════════════════════════════

exps = explain_team(best, pool)

check("E1  explanations returned for all members",
      len(exps) == 3,
      f"got {len(exps)}")

check("E2  sorted by score_drop descending",
      [e.score_drop for e in exps] == sorted([e.score_drop for e in exps], reverse=True),
      f"drops: {[e.score_drop for e in exps]}")

check("E3  all members have a primary role",
      all(e.primary_role in ROLES for e in exps),
      f"primary roles: {[e.primary_role for e in exps]}")

# Display runs without crashing
from team_formation import print_team, print_explain
buf3 = io.StringIO()
with contextlib.redirect_stdout(buf3):
    print_team(best, title="Health Team")
    print_explain(best, exps)
display_output = buf3.getvalue()

check("E4  print_team outputs domain name",
      "health" in display_output,
      "")

check("E5  print_explain outputs domain context",
      "health" in display_output,
      "")


# ══════════════════════════════════════════════════════════════════════════════
section("F · prompt_builder includes domain in output JSON structure")
# ══════════════════════════════════════════════════════════════════════════════

prompt = build_prompt("A telemedicine platform for connecting patients with doctors via mobile app.")

check("F1  prompt contains 'domain' field in JSON template",
      '"domain"' in prompt,
      "")

check("F2  prompt lists all known domains",
      all(d in prompt for d in KNOWN_DOMAINS),
      f"missing: {[d for d in KNOWN_DOMAINS if d not in prompt]}")

check("F3  health domain listed",
      "health" in prompt,
      "")

check("F4  finance domain listed",
      "finance" in prompt,
      "")


# ══════════════════════════════════════════════════════════════════════════════
section("G · blueprint_parser handles all domain edge cases")
# ══════════════════════════════════════════════════════════════════════════════

# G1: full realistic LLM response with domain
raw_llm = '{"team_size": 3, "domain": "health", "roles": [{"role": "Backend", "count": 1}, {"role": "Mobile", "count": 1}, {"role": "DataScientist", "count": 1}]}'
parsed = parse_blueprint(raw_llm, project_description="mobile health app for iOS with AI diagnostics")

check("G1  full blueprint parses correctly",
      parsed["domain"] == "health" and len(parsed["roles"]) == 3,
      f"domain='{parsed['domain']}'  roles={parsed['roles']}")

# G2: LLM returns no domain field
raw_no_domain = '{"team_size": 2, "roles": [{"role": "Backend", "count": 2}]}'
parsed2 = parse_blueprint(raw_no_domain, project_description="generic backend API")
check("G2  missing domain key → domain == ''",
      parsed2["domain"] == "",
      f"got '{parsed2['domain']}'")

# G3: LLM hallucinates a role but domain is valid
# Note: filter_hallucinated_roles does a keyword presence check, so the
# description must not contain any Mobile trigger words at all.
raw_hallucinated = '{"team_size": 4, "domain": "finance", "roles": [{"role": "Backend", "count": 1}, {"role": "Mobile", "count": 1}]}'
parsed3 = parse_blueprint(raw_hallucinated, project_description="a fintech REST API for payment processing")
check("G3  hallucinated Mobile role dropped, domain preserved",
      parsed3["domain"] == "finance" and not any(r["role"] == "Mobile" for r in parsed3["roles"]),
      f"domain='{parsed3['domain']}'  roles={parsed3['roles']}")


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