

import argparse

from .models import ROLES
from .pool import load_pool_from_features
from .search import form_team, _min_team_size
from .explain import explain_team
from .display import print_team, print_team_verbose, print_explain
from .domain_affinity import KNOWN_DOMAINS


def _parse_requirements(req_str: str) -> dict[str, int]:
    """
    Parse "Backend:1,Frontend:1,DevOps:1" → {"Backend": 1, "Frontend": 1, "DevOps": 1}.
    Case-insensitive: "devops", "DEVOPS", "DevOps" all resolve to "DevOps".
    """
    role_lookup = {r.lower(): r for r in ROLES}
    result = {}
    for part in req_str.split(","):
        part = part.strip()
        if ":" in part:
            role, count = part.split(":", 1)
            role, count = role.strip(), int(count.strip())
        else:
            role, count = part.strip(), 1
        canonical = role_lookup.get(role.lower())
        if not canonical:
            raise ValueError(f"Unknown role '{role}'. Valid: {ROLES}")
        result[canonical] = count
    return result


def _parse_skills(skills_args: list[str]) -> dict[str, list[str]]:
    """
    Parse ["Backend:python,django", "Frontend:react,typescript"]
    → {"Backend": ["python", "django"], "Frontend": ["react", "typescript"]}
    """
    role_lookup = {r.lower(): r for r in ROLES}
    result = {}
    for arg in (skills_args or []):
        if ":" not in arg:
            raise ValueError(f"--skills must be 'Role:skill1,skill2,...'  got: '{arg}'")
        role, skills_str = arg.split(":", 1)
        canonical = role_lookup.get(role.strip().lower())
        if not canonical:
            raise ValueError(f"Unknown role '{role}'. Valid: {ROLES}")
        result[canonical] = [s.strip().lower() for s in skills_str.split(",") if s.strip()]
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description="Form optimal teams using team coverage probability + skill + domain affinity.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""

Known domains: {', '.join(sorted(KNOWN_DOMAINS))}
        """,
    )
    p.add_argument(
        "--pool", default="output_features/",
        help="Directory of *_features.json files (default: output_features/)",
    )
    p.add_argument(
        "--require", required=True,
        help="Role requirements, e.g. 'Backend:1,Frontend:1,DevOps:1'",
    )
    p.add_argument(
        "--skills", action="append", metavar="ROLE:skill1,skill2,...",
        help=(
            "Tech stack preferences per role. Repeatable.\n"
            "  e.g. --skills 'Backend:python,django,postgresql'\n"
            "       --skills 'Frontend:react,typescript,tailwind'\n"
            "       --skills 'DevOps:docker,kubernetes,terraform'"
        ),
    )
    p.add_argument(
        "--domain", default="", metavar="DOMAIN",
        help=(
            "Project application domain. Developers with prior experience in "
            "this domain are prioritised.\n"
            f"Known domains: {', '.join(sorted(KNOWN_DOMAINS))}"
        ),
    )
    p.add_argument("--top-k", type=int, default=3,
                   help="Number of alternative teams to show (default: 3)")
    p.add_argument("--min-confidence", type=float, default=0.40,
                   help="Coverage threshold below which a role is flagged (default: 0.40)")
    p.add_argument("--team-size", type=int, default=None,
                   help="Override team size (default: inferred from requirements)")
    p.add_argument("--verbose", action="store_true",
                   help="Show full per-developer probability breakdown")
    p.add_argument("--explain", action="store_true",
                   help="Explain each member's unique contribution and replaceability")

    args = p.parse_args()

    # Validate domain
    domain = args.domain.strip().lower() if args.domain else ""
    if domain and domain not in KNOWN_DOMAINS:
        p.error(
            f"Unknown domain '{domain}'.\n"
            f"Known domains: {', '.join(sorted(KNOWN_DOMAINS))}"
        )

    print(f"Loading pool from '{args.pool}' ...")
    pool = load_pool_from_features(args.pool)

    requirements      = _parse_requirements(args.require)
    skill_preferences = _parse_skills(args.skills) if args.skills else {}

    print(f"Requirements : {requirements}")
    if skill_preferences:
        print("Skill prefs  :")
        for role, skills in skill_preferences.items():
            print(f"  {role:<16} {', '.join(skills)}")
    if domain:
        print(f"Domain       : {domain}")
    k = args.team_size or _min_team_size(requirements)
    print(f"Team size    : {k}\n")

    teams = form_team(
        pool,
        requirements,
        skill_preferences=skill_preferences,
        project_domain=domain,
        top_k=args.top_k,
        min_confidence=args.min_confidence,
        team_size=args.team_size,
    )

    for i, team in enumerate(teams, 1):
        label = "Option 1 (best)" if i == 1 else f"Option {i}"
        print_team(team, title=label)
        if args.verbose:
            print_team_verbose(team)
        if args.explain:
            explanations = explain_team(team, pool)
            print_explain(team, explanations)

    if teams and not teams[0].is_viable(args.min_confidence):
        print("\n[warn] Best team has coverage gaps. Add more developers to the pool.")


if __name__ == "__main__":
    main()