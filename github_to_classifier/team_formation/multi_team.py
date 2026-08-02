

import itertools
import random
from math import comb as _comb
from typing import Optional

from .models import Developer, TeamResult
from .coverage import team_coverage, score_team
from .search import form_team, _min_team_size


def assign_multiple_teams(
    pool: list[Developer],
    projects: list[dict],
    min_confidence: float = 0.40,
) -> list[dict]:

    used    = set()
    results = []

    def _difficulty(proj: dict) -> float:
        avail  = [d for d in pool if d.name not in used]
        if not avail:
            return float("inf")
        roles  = list(proj["requirements"].keys())
        prefs  = proj.get("skill_preferences", {})
        domain = proj.get("domain", "")
        k      = _min_team_size(proj["requirements"])
        if len(avail) < k:
            return float("inf")
        # Shuffle so we sample diverse combinations, not always the first-N
        # alphabetically.  Cap at 500 to bound the cost on large pools.
        shuffled  = list(avail)
        random.shuffle(shuffled)
        n_sample  = min(500, _comb(len(shuffled), k))
        best      = 0.0
        evaluated = 0
        for combo in itertools.combinations(shuffled, k):
            _, adj, _, _ = team_coverage(list(combo), roles, prefs, domain)
            score        = score_team(adj)
            if score > best:
                best = score
            evaluated += 1
            if evaluated >= n_sample:
                break
        return -best  # negate so highest difficulty = lowest best score

    for proj in sorted(projects, key=_difficulty, reverse=True):
        name   = proj.get("name", "Unnamed")
        reqs   = proj["requirements"]
        prefs  = proj.get("skill_preferences", {})
        domain = proj.get("domain", "")
        avail  = [d for d in pool if d.name not in used]
        k      = _min_team_size(reqs)

        if len(avail) < k:
            results.append({
                "project": name,
                "team":    None,
                "error":   f"Only {len(avail)} developers left, need {k}",
            })
            continue

        try:
            teams = form_team(
                avail, reqs,
                skill_preferences=prefs,
                project_domain=domain,
                top_k=1,
                min_confidence=min_confidence,
            )
            best = teams[0]
            for dev in best.members:
                used.add(dev.name)
            results.append({"project": name, "team": best, "error": None})
        except Exception as e:
            results.append({"project": name, "team": None, "error": str(e)})

    return results