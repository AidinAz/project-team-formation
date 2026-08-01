

import math
from typing import Optional

from .models import Developer, TeamResult, ROLES
from .affinity import compute_skill_affinity, apply_skill_affinity
from .domain_affinity import compute_domain_affinity, apply_domain_affinity


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(dev_a: Developer, dev_b: Developer) -> float:
    a = {
        k: float(v) for k, v in dev_a.features.items()
        if k != "domain_scores" and isinstance(v, (int, float)) and v
    }
    b = {
        k: float(v) for k, v in dev_b.features.items()
        if k != "domain_scores" and isinstance(v, (int, float)) and v
    }
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot    = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(min(dot / (norm_a * norm_b), 1.0), 4)


def _build_sim_cache(members: list[Developer]) -> dict[tuple[str, str], float]:
    """Pre-compute all pairwise cosine similarities for a team."""
    cache: dict[tuple[str, str], float] = {}
    for i, da in enumerate(members):
        for db in members[i + 1:]:
            s = _cosine_similarity(da, db)
            cache[(da.name, db.name)] = s
            cache[(db.name, da.name)] = s
    return cache


def _max_sim_to_prior(
    dev: Developer,
    prior: list[Developer],
    cache: dict[tuple[str, str], float],
) -> float:
    """Highest cosine similarity between dev and any already-counted contributor."""
    if not prior:
        return 0.0
    return max(cache.get((dev.name, p.name), 0.0) for p in prior)


def team_coverage(
    members: list[Developer],
    required_roles: list[str],
    skill_preferences: Optional[dict[str, list[str]]] = None,
    project_domain: str = "",
    sim_cache: Optional[dict[tuple[str, str], float]] = None,
    no_penalty_roles: Optional[set[str]] = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]], dict[str, float]]:

    prefs = skill_preferences or {}
    no_penalty = no_penalty_roles or set()

    # ── Skill affinities (per dev, per role) ──────────────────────
    affinities: dict[str, dict[str, float]] = {}
    for dev in members:
        affinities[dev.name] = {
            role: compute_skill_affinity(dev, prefs.get(role, []))
            for role in required_roles
        }

    # ── Domain affinities (per dev, role-independent) ─────────────
    domain_affinities: dict[str, float] = {
        dev.name: compute_domain_affinity(dev, project_domain)
        for dev in members
    }

    # Use a pre-built pool-level cache when available (passed from form_team
    # so it is computed once for the whole pool, not once per combination).
    # Fall back to building a team-level cache for standalone calls.
    if sim_cache is None:
        sim_cache = _build_sim_cache(members)

    base_coverage: dict[str, float] = {}
    adjusted_coverage: dict[str, float] = {}

    for role in required_roles:
        # Collect per-developer (base_p, adj_p) for this role.
        role_data: list[tuple[Developer, float, float]] = []
        for dev in members:
            base_p = dev.prob(role)
            skill_aff  = affinities[dev.name][role]
            domain_aff = domain_affinities[dev.name]
            adj_p = apply_skill_affinity(base_p, skill_aff)
            adj_p = apply_domain_affinity(adj_p, domain_aff)
            role_data.append((dev, base_p, adj_p))


        role_data.sort(key=lambda x: x[2], reverse=True)


        skip_penalty = role in no_penalty

        p_none_base  = 1.0
        p_none_adj   = 1.0
        base_prior:  list[Developer] = []
        adj_prior:   list[Developer] = []

        for dev, base_p, adj_p in role_data:
            # Base coverage — deflate by similarity to prior base contributors
            base_sim   = 0.0 if skip_penalty else _max_sim_to_prior(dev, base_prior, sim_cache)
            eff_base   = base_p * (1.0 - base_sim)
            p_none_base *= (1.0 - eff_base)
            base_prior.append(dev)

            # Adjusted coverage — deflate by similarity to prior adj contributors
            adj_sim    = 0.0 if skip_penalty else _max_sim_to_prior(dev, adj_prior, sim_cache)
            eff_adj    = adj_p * (1.0 - adj_sim)
            p_none_adj *= (1.0 - eff_adj)
            adj_prior.append(dev)

        base_coverage[role]     = round(1.0 - p_none_base, 6)
        adjusted_coverage[role] = round(1.0 - p_none_adj,  6)

    return base_coverage, adjusted_coverage, affinities, domain_affinities


def score_team(coverage: dict[str, float]) -> float:

    values = list(coverage.values())
    if not values:
        return 0.0
    log_sum = sum(math.log(max(v, 1e-9)) for v in values)
    return round(math.exp(log_sum / len(values)), 6)


def build_result(
    members: list[Developer],
    required_roles: list[str],
    min_confidence: float,
    skill_preferences: Optional[dict[str, list[str]]] = None,
    project_domain: str = "",
    sim_cache: Optional[dict[tuple[str, str], float]] = None,
    no_penalty_roles: Optional[set[str]] = None,
) -> TeamResult:
    """Build a TeamResult from a set of members and role requirements."""
    prefs = skill_preferences or {}
    base_cov, adj_cov, affinities, domain_affs = team_coverage(
        members, required_roles, prefs, project_domain, sim_cache,
        no_penalty_roles,
    )

    has_prefs   = bool(prefs or project_domain)
    scoring_cov = adj_cov if has_prefs else base_cov
    score       = score_team(scoring_cov)
    weakest     = min(scoring_cov.items(), key=lambda x: x[1])
    gaps        = [r for r, p in scoring_cov.items() if p < min_confidence]

    return TeamResult(
        members=list(members),
        coverage=base_cov,
        adjusted_coverage=adj_cov,
        team_score=score,
        weakest_role=weakest,
        gaps=gaps,
        skill_preferences=prefs,
        affinities=affinities,
        project_domain=project_domain,
        domain_affinities=domain_affs,
    )