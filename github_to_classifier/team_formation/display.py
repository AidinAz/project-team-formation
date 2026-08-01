

from .models import TeamResult, MemberExplanation, ROLES
from .affinity import apply_skill_affinity
from .domain_affinity import apply_domain_affinity

# ── ANSI colour constants ─────────────────────────────────────────────────────
BOLD  = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[92m"
AMBER = "\033[93m"
RED   = "\033[91m"
DIM   = "\033[2m"
CYAN  = "\033[96m"


def _bar(prob: float, width: int = 22) -> str:
    """Render a probability as a coloured bar string."""
    filled = round(prob * width)
    bar    = "█" * filled + "░" * (width - filled)
    if prob >= 0.65:   color = GREEN
    elif prob >= 0.40: color = AMBER
    else:              color = RED
    return f"{color}{bar}{RESET} {prob:.1%}"


def print_team(result: TeamResult, title: str = "Team") -> None:
    """Print a team result with role coverage and member list."""
    W        = 66
    has_adj  = bool(result.skill_preferences or result.project_domain)

    print(f"\n{'═' * W}")
    print(f"  {BOLD}{title}{RESET}")
    print(f"{'═' * W}")
    print(f"  Team score  : {result.team_score:.4f}  (geometric mean of coverage)")
    print(f"  Weakest role: {result.weakest_role[0]} at {result.weakest_role[1]:.1%}")
    if result.gaps:
        print(f"  Gaps (<40%) : {', '.join(result.gaps)}")
    else:
        print(f"  Gaps (<40%) : none")

    if result.project_domain:
        print(f"  Domain      : {CYAN}{result.project_domain}{RESET}")

    if has_adj:
        label = "base → adjusted"
        if result.skill_preferences and result.project_domain:
            label = "base → skill + domain adjusted"
        elif result.project_domain:
            label = "base → domain adjusted"
        else:
            label = "base → skill adjusted"

        print(f"\n  Role coverage  ({label}):")
        for role in sorted(result.adjusted_coverage, key=lambda r: -result.adjusted_coverage[r]):
            base     = result.coverage.get(role, 0)
            adj      = result.adjusted_coverage[role]
            prefs    = result.skill_preferences.get(role, [])
            pref_str = f"  [{', '.join(prefs)}]" if prefs else ""
            delta    = adj - base
            if abs(delta) >= 0.005:  # only show when meaningful (≥ 0.5%)
                sign      = f"{GREEN}+{delta:.1%}{RESET}" if delta >= 0 else f"{RED}{delta:.1%}{RESET}"
                delta_str = f"  (base {base:.0%}, Δ{sign})"
            else:
                delta_str = f"  (base {base:.0%})"
            print(f"    {role:<16} {_bar(adj)}{delta_str}{pref_str}")
    else:
        print(f"\n  Role coverage (team-level):")
        for role, cov in sorted(result.coverage.items(), key=lambda x: -x[1]):
            print(f"    {role:<16} {_bar(cov)}")

    print(f"\n  Members:")
    for dev in result.members:
        role_str    = "  ".join(
            f"{r}={dev.prob(r):.0%}" for r in ROLES if dev.prob(r) >= 0.15
        )
        domain_aff  = result.domain_affinities.get(dev.name)
        domain_hint = ""
        if result.project_domain and domain_aff is not None:
            if domain_aff >= 0.70:
                domain_hint = f"  {GREEN}[domain ✓ {domain_aff:.2f}]{RESET}"
            elif domain_aff <= 0.40:
                domain_hint = f"  {DIM}[domain {domain_aff:.2f}]{RESET}"
        print(f"    @{dev.name:<22} {role_str or '(no strong role)'}{domain_hint}")
    print(f"{'═' * W}")


def print_team_verbose(result: TeamResult) -> None:
    """Print full probability breakdown for every developer on the team."""
    has_prefs = bool(result.skill_preferences)
    domain    = result.project_domain

    print(f"\n  Full breakdown:")
    for dev in result.members:
        domain_aff  = result.domain_affinities.get(dev.name, 1.0)
        domain_note = ""
        if domain:
            if domain_aff > 1.0:
                domain_note = f"  {GREEN}domain_aff={domain_aff:.2f} (boost){RESET}"
            elif domain_aff < 1.0:
                domain_note = f"  {AMBER}domain_aff={domain_aff:.2f} (penalty){RESET}"
            else:
                domain_note = f"  {DIM}domain_aff={domain_aff:.2f} (neutral){RESET}"
        print(f"\n    @{dev.name}{domain_note}")
        for role in ROLES:
            p   = dev.prob(role)
            bar = "█" * round(p * 15) + "░" * (15 - round(p * 15))
            cov = result.coverage.get(role)
            aff = result.affinities.get(dev.name, {}).get(role)

            parts = []
            if cov is not None and p >= 0.10:
                parts.append(f"team coverage {cov:.0%}")

            if p >= 0.10:
                adj_p = p
                if has_prefs and aff is not None and role in result.skill_preferences:
                    adj_p = apply_skill_affinity(adj_p, aff)
                    parts.append(f"skill_aff {aff:.2f}")
                if domain:
                    adj_p = apply_domain_affinity(adj_p, domain_aff)
                    parts.append(f"→ final {adj_p:.0%}")

            suffix = f"  [{', '.join(parts)}]" if parts else ""
            print(f"      {role:<16} {bar} {p:.0%}{suffix}")


def print_explain(result: TeamResult, explanations: list[MemberExplanation]) -> None:
    """Print a human-readable explanation of each team member's contribution."""
    W = 66
    print(f"\n{'─' * W}")
    print(f"  {BOLD}Team explanation{RESET}")
    print(f"  Full team score: {result.team_score:.4f}")
    if result.project_domain:
        print(f"  Domain context : {CYAN}{result.project_domain}{RESET}")
    print(f"{'─' * W}")

    for exp in explanations:
        dev   = exp.developer
        drops = exp.marginal_drops

        # Impact label
        if exp.score_drop >= 0.10:
            impact_color, impact_label = RED,   "critical"
        elif exp.score_drop >= 0.04:
            impact_color, impact_label = AMBER, "important"
        else:
            impact_color, impact_label = GREEN, "supporting"

        # Replaceability label
        if exp.best_replacement is None:
            rep_str = f"{DIM}no replacement available{RESET}"
        elif exp.is_replaceable:
            rep_str = (f"{GREEN}replaceable{RESET} by @{exp.best_replacement} "
                       f"(score: {exp.replacement_score:.4f})")
        else:
            rep_str = (f"{AMBER}hard to replace{RESET}  "
                       f"best: @{exp.best_replacement} "
                       f"(score: {exp.replacement_score:.4f}, "
                       f"-{result.team_score - exp.replacement_score:.4f})")

        # Flag single-swap upgrade estimates
        if exp.replacement_score > result.team_score + 0.005:
            upgrade = exp.replacement_score - result.team_score
            rep_str += (f"  {GREEN}(single-swap estimate +{upgrade:.4f} — "
                        f"check --top-k results for actual ranking){RESET}")

        # Domain affinity note
        domain_aff = result.domain_affinities.get(dev.name)
        domain_note = ""
        if result.project_domain and domain_aff is not None:
            if domain_aff >= 0.70:
                domain_note = f"  {GREEN}strong domain match ({domain_aff:.2f}){RESET}"
            elif domain_aff <= 0.40:
                domain_note = f"  {AMBER}weak domain match ({domain_aff:.2f}){RESET}"

        print(f"\n  {BOLD}@{dev.name}{RESET}{domain_note}")
        print(f"  {'─' * 40}")
        print(f"  Role         : {exp.primary_role}  "
              f"({impact_color}{impact_label}{RESET}, "
              f"score -{exp.score_drop:.4f} if removed)")

        significant = {r: d for r, d in drops.items() if d >= 0.005}
        if significant:
            print(f"  Contributes  :", end="")
            for role, drop in sorted(significant.items(), key=lambda x: -x[1]):
                bar = "█" * round(drop * 15)
                print(f"  {role} {RED}-{drop:.1%}{RESET} {DIM}{bar}{RESET}", end="")
            print()

        print(f"  Without them : team score {exp.score_without:.4f}  "
              f"({RED}-{exp.score_drop:.4f}{RESET} from {result.team_score:.4f})")
        print(f"  Replacement  : {rep_str}")

        unique_roles = [r for r, d in drops.items() if d >= 0.15]
        if unique_roles:
            print(f"  Unique value : sole/primary provider of "
                  f"{', '.join(unique_roles)} coverage "
                  f"(no one else on team covers this strongly)")

    print(f"\n{'─' * W}")

    critical    = [e for e in explanations if e.score_drop >= 0.10 and not e.is_replaceable]
    important   = [e for e in explanations if e.score_drop >= 0.10 and e.is_replaceable]
    replaceable = [e for e in explanations if e.score_drop < 0.10 and e.is_replaceable]

    print(f"  {BOLD}Risk summary{RESET}")
    if critical:
        names = ", ".join(f"@{e.developer.name}" for e in critical)
        print(f"  {RED}High risk{RESET}  : {names} — critical and hard to replace")
    if important:
        names = ", ".join(f"@{e.developer.name}" for e in important)
        print(f"  {AMBER}Key member{RESET} : {names} — critical but a replacement exists")
    if replaceable:
        names = ", ".join(f"@{e.developer.name}" for e in replaceable)
        print(f"  {GREEN}Flexible{RESET}   : {names} — can be swapped without major loss")
    if not critical and not important:
        print(f"  {GREEN}No single point of failure{RESET} — all members are replaceable")
    print(f"{'─' * W}")


def print_multi_project_results(results: list[dict]) -> None:
    """Print results from assign_multiple_teams."""
    W = 66
    print(f"\n{'═' * W}")
    print(f"  {BOLD}Multi-project assignment{RESET}")
    print(f"{'═' * W}")
    for r in results:
        print(f"\n  Project: {r['project']}")
        if r["team"] is None:
            print(f"    ERROR: {r['error']}")
        else:
            team  = r["team"]
            names = ", ".join(f"@{d.name}" for d in team.members)
            print(f"    Team  : {names}")
            print(f"    Score : {team.team_score:.4f}")
            if team.project_domain:
                print(f"    Domain: {CYAN}{team.project_domain}{RESET}")
            for role, cov in team.adjusted_coverage.items():
                print(f"    {role:<16} {cov:.1%}")
            if team.gaps:
                print(f"    Gaps  : {', '.join(team.gaps)}")