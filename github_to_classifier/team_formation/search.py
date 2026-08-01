import itertools
from math import comb
from typing import Optional

from .models import Developer, TeamResult
from .coverage import build_result, team_coverage, score_team, _build_sim_cache
from .affinity import compute_skill_affinity, apply_skill_affinity
from .domain_affinity import compute_domain_affinity, apply_domain_affinity


EXHAUSTIVE_BUDGET = 500_000


def _min_team_size(requirements: dict[str, int]) -> int:
    return max(sum(requirements.values()), len(requirements))


def _adj_prob(
    dev: Developer,
    role: str,
    skills: list[str],
    project_domain: str,
) -> float:
    """Adjusted probability for a single dev/role (skill × domain affinity)."""
    return apply_domain_affinity(
        apply_skill_affinity(dev.prob(role), compute_skill_affinity(dev, skills)),
        compute_domain_affinity(dev, project_domain),
    )


def _count_satisfied(
    members: list[Developer],
    requirements: dict[str, int],
    skill_preferences: dict[str, list[str]],
    project_domain: str,
    min_role_prob: float = 0.30,
) -> bool:

    # Expand each role into one slot per required unit (Backend:2 → two slots).
    slots: list[str] = []
    for role, required_count in requirements.items():
        if required_count and required_count > 0:
            slots.extend([role] * required_count)
    if not slots:
        return True

    # A team that is too small to fill every slot can never be feasible.
    if len(members) < len(slots):
        return False

    # Per (developer, role) qualification, computed once for each distinct role.
    required_roles = {role for role in requirements if requirements.get(role, 0) > 0}
    qualifies: list[set[str]] = []
    for dev in members:
        dev_roles = {
            role for role in required_roles
            if _adj_prob(dev, role, skill_preferences.get(role, []), project_domain)
            >= min_role_prob
        }
        qualifies.append(dev_roles)


    slot_owner: list[int] = [-1] * len(slots)

    def _augment(dev_i: int, visited: list[bool]) -> bool:
        for si, role in enumerate(slots):
            if visited[si] or role not in qualifies[dev_i]:
                continue
            visited[si] = True
            if slot_owner[si] == -1 or _augment(slot_owner[si], visited):
                slot_owner[si] = dev_i
                return True
        return False

    for dev_i in range(len(members)):
        _augment(dev_i, [False] * len(slots))

    return all(owner != -1 for owner in slot_owner)


def form_team(
    pool: list[Developer],
    requirements: dict[str, int],
    skill_preferences: Optional[dict[str, list[str]]] = None,
    project_domain: str = "",
    top_k: int = 1,
    min_confidence: float = 0.40,
    exclude: Optional[set[str]] = None,
    team_size: Optional[int] = None,
) -> list[TeamResult]:
    exclude     = exclude or set()
    active_pool = [d for d in pool if d.name not in exclude]
    required    = list(requirements.keys())
    k           = team_size or _min_team_size(requirements)
    prefs       = skill_preferences or {}


    no_penalty_roles = {r for r, c in requirements.items() if c > 1}

    if len(active_pool) < k:
        raise ValueError(
            f"Need at least {k} developers but only {len(active_pool)} available."
        )

    pool_sim_cache = _build_sim_cache(active_pool)


    def _rank_key(team: TeamResult) -> tuple[bool, float]:
        satisfied = _count_satisfied(
            team.members, requirements, prefs, project_domain
        )
        return (satisfied, team.team_score)

    n_combos = comb(len(active_pool), k)
    if n_combos <= EXHAUSTIVE_BUDGET:
        results = _exhaustive_search(
            active_pool, required, k, min_confidence, prefs, project_domain,
            pool_sim_cache, no_penalty_roles,
        )
        results.sort(key=_rank_key, reverse=True)
    else:

        reduced = _prune_pool(
            active_pool, required, k, prefs, project_domain, EXHAUSTIVE_BUDGET
        )
        results = _exhaustive_search(
            reduced, required, k, min_confidence, prefs, project_domain,
            pool_sim_cache, no_penalty_roles,
        )
        results.sort(key=_rank_key, reverse=True)

        polished: list[TeamResult] = []
        seen: set[frozenset] = set()
        # Polish more seeds than requested so distinct strong optima surface.
        for seed in results[:max(top_k * 3, 5)]:
            best = _local_search(
                seed, active_pool, required, min_confidence, prefs,
                project_domain, pool_sim_cache, no_penalty_roles, _rank_key,
            )
            fk = frozenset(d.name for d in best.members)
            if fk not in seen:
                seen.add(fk)
                polished.append(best)
        polished.sort(key=_rank_key, reverse=True)
        results = polished

    return results[:top_k]


def _exhaustive_search(
    pool: list[Developer],
    required_roles: list[str],
    k: int,
    min_confidence: float,
    skill_preferences: dict,
    project_domain: str,
    sim_cache: Optional[dict] = None,
    no_penalty_roles: Optional[set[str]] = None,
) -> list[TeamResult]:
    """Evaluate all C(n,k) combinations — guaranteed optimal."""
    return [
        build_result(list(combo), required_roles, min_confidence,
                     skill_preferences, project_domain, sim_cache,
                     no_penalty_roles)
        for combo in itertools.combinations(pool, k)
    ]


def _prune_pool(
    pool: list[Developer],
    required_roles: list[str],
    k: int,
    skill_preferences: dict,
    project_domain: str,
    budget: int,
) -> list[Developer]:

    if len(pool) <= k:
        return list(pool)

    def relevance(dev: Developer) -> tuple[float, float]:
        per_role = [
            _adj_prob(dev, role, skill_preferences.get(role, []), project_domain)
            for role in required_roles
        ]
        return (max(per_role), sum(per_role))

    ranked = sorted(pool, key=relevance, reverse=True)

    # Largest R such that C(R, k) ≤ budget (R ≥ k so at least one team exists).
    r = k
    while r < len(pool) and comb(r + 1, k) <= budget:
        r += 1
    return ranked[:r]


def _local_search(
    start: TeamResult,
    full_pool: list[Developer],
    required_roles: list[str],
    min_confidence: float,
    skill_preferences: dict,
    project_domain: str,
    sim_cache: Optional[dict],
    no_penalty_roles: Optional[set[str]],
    rank_key,
) -> TeamResult:

    current = start
    current_names = {d.name for d in current.members}

    improved = True
    while improved:
        improved = False
        for i in range(len(current.members)):
            for cand in full_pool:
                if cand.name in current_names:
                    continue
                trial_members = list(current.members)
                trial_members[i] = cand
                trial = build_result(
                    trial_members, required_roles, min_confidence,
                    skill_preferences, project_domain, sim_cache, no_penalty_roles,
                )
                if rank_key(trial) > rank_key(current):
                    current = trial
                    current_names = {d.name for d in current.members}
                    improved = True
                    break  # first-improvement: restart the scan
            if improved:
                break

    return current