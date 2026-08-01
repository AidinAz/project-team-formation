

from typing import Optional

from .models import Developer, TeamResult, MemberExplanation
from .coverage import team_coverage, score_team


def explain_team(
    result: TeamResult,
    pool: list[Developer],
    skill_preferences: Optional[dict[str, list[str]]] = None,
    replaceability_threshold: float = 0.95,
) -> list[MemberExplanation]:

    prefs       = skill_preferences if skill_preferences is not None else result.skill_preferences
    domain      = result.project_domain
    required    = list(result.coverage.keys())
    scoring_cov = result.adjusted_coverage if (prefs or domain) else result.coverage
    full_score  = result.team_score

    non_members  = {d.name for d in pool} - {d.name for d in result.members}
    explanations = []

    for dev in result.members:
        without = [d for d in result.members if d.name != dev.name]

        # ── Coverage without this developer ───────────────────────
        _, adj_without, _, _ = team_coverage(without, required, prefs, domain)
        base_without, _, _, _ = team_coverage(without, required, {}, "")
        cov_without   = adj_without if (prefs or domain) else base_without
        score_without = score_team(cov_without)

        # ── Marginal drops per role ────────────────────────────────
        drops = {
            r: round(scoring_cov[r] - cov_without.get(r, 0), 4)
            for r in required
        }
        primary_role = max(drops, key=lambda r: drops[r])

        # ── Find best replacement (consistent scoring: same prefs + domain) ──
        best_replacement       = None
        best_replacement_score = 0.0

        for candidate_name in non_members:
            candidate = next((d for d in pool if d.name == candidate_name), None)
            if candidate is None:
                continue
            replacement_team = without + [candidate]
            _, adj_r, _, _ = team_coverage(replacement_team, required, prefs, domain)
            base_r, _, _, _ = team_coverage(replacement_team, required, {}, "")
            cov_r   = adj_r if (prefs or domain) else base_r
            score_r = score_team(cov_r)
            if score_r > best_replacement_score:
                best_replacement_score = score_r
                best_replacement       = candidate_name

        is_replaceable = best_replacement_score >= full_score * replaceability_threshold

        explanations.append(MemberExplanation(
            developer=dev,
            marginal_drops=drops,
            primary_role=primary_role,
            score_without=round(score_without, 4),
            score_drop=round(full_score - score_without, 4),
            best_replacement=best_replacement,
            replacement_score=round(best_replacement_score, 4),
            is_replaceable=is_replaceable,
        ))

    explanations.sort(key=lambda e: e.score_drop, reverse=True)
    return explanations