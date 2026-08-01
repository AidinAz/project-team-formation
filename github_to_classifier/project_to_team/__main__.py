"""
main.py
-------
End-to-end pipeline: project description → team blueprint → team formation.

    1. Accepts a plain-English project description (CLI or interactive)
    2. Sends it to a local Ollama LLM to extract roles, counts, and domain
    3. Parses and validates the blueprint (hallucination guard included)
    4. Loads a developer pool from output_features/
    5. Runs form_team() with the extracted roles, optional skill preferences,
       and the extracted project domain — so domain-experienced developers
       are prioritised automatically

Usage
-----
    # Interactive mode
    python project_to_team/main.py

    # Pass description directly
    python project_to_team/main.py --project "A mobile health app for iOS and Android"

    # With skill preferences and explanation
    python project_to_team/main.py \\
        --project "A fintech dashboard with REST API, React frontend, and fraud detection ML" \\
        --skills "Backend:python,django,postgresql" \\
        --skills "Frontend:react,typescript,tailwind" \\
        --top-k 3 --explain

    # Override domain if LLM gets it wrong
    python project_to_team/main.py --project "..." --domain finance

    # Use a different Ollama model
    python project_to_team/main.py --project "..." --model mistral

Setup
-----
    1. Install Ollama:  https://ollama.com/download
                        or:  brew install ollama
    2. Pull a model:    ollama pull llama3.1
    3. Start Ollama:    ollama serve          (runs in background)
    4. Extract developer features first:
           python extract_features_batch.py
    5. Run this script from github_to_classifier/:
           python project_to_team/main.py
"""

import sys
import os

# ── Path fix ──────────────────────────────────────────────────────────────────
# Add this file's directory (project_to_team/) to sys.path so that bare
# imports like `import ollama_client` resolve to sibling files in this folder.
# The parent directory (github_to_classifier/) is already on the path from
# where the script is launched, giving access to team_formation/, config.py etc.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse

import ollama_client
import prompt_builder
import blueprint_parser
import formatter
from config import DEFAULT_MODEL
from team_formation import (
    load_pool_from_features,
    form_team,
    explain_team,
    print_team,
    print_team_verbose,
    print_explain,
    KNOWN_DOMAINS,
)
from team_formation.search import _min_team_size

BOLD  = "\033[1m"
RESET = "\033[0m"
CYAN  = "\033[96m"
DIM   = "\033[2m"


# ── Blueprint generation ───────────────────────────────────────────────────────

def generate_blueprint(
    project_description: str,
    model: str = DEFAULT_MODEL,
    debug: bool = False,
) -> dict:
    """Full pipeline: description → validated blueprint dict with domain."""
    print(f"\n  Using model : {model}")
    print(  "  Analysing project description …", flush=True)

    prompt   = prompt_builder.build(project_description)
    raw_text = ollama_client.generate(prompt, model=model)
    return blueprint_parser.parse(raw_text, project_description=project_description, debug=debug)


# ── Skill preferences parsing ─────────────────────────────────────────────────

def _parse_skills(skills_args: list[str]) -> dict[str, list[str]]:
    """
    Parse ["Backend:python,django", "Frontend:react,typescript"]
    → {"Backend": ["python", "django"], "Frontend": ["react", "typescript"]}
    """
    from team_formation.models import ROLES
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


# ── Interactive input ──────────────────────────────────────────────────────────

def prompt_for_description() -> str:
    """Ask the user to type a project description interactively."""
    print("\n" + "─" * 65)
    print("  PROJECT DESCRIPTION")
    print("─" * 65)
    print("  Describe your project in plain English.")
    print("  Include: what it does, tech you have in mind,")
    print("  platform (web/mobile/both), any AI/data components.")
    print("  Press Enter twice when done.\n")

    lines = []
    while True:
        line = input("  > ")
        if line == "" and lines and lines[-1] == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run(
    project_description: str,
    model: str = DEFAULT_MODEL,
    pool_dir: str = "output_features/",
    skill_preferences: dict | None = None,
    domain_override: str = "",
    top_k: int = 1,
    min_confidence: float = 0.40,
    explain: bool = False,
    verbose: bool = False,
    debug: bool = False,
) -> list:
    """Full end-to-end pipeline. Returns TeamResult list ranked best first."""

    # ── Step 1: LLM blueprint ─────────────────────────────────────
    blueprint = generate_blueprint(project_description, model=model, debug=debug)
    formatter.print_blueprint(blueprint)

    requirements = {r["role"]: r["count"] for r in blueprint["roles"]}
    if not requirements:
        sys.exit("\n[ERROR] No roles extracted from project description.\n")

    # ── Step 2: Resolve domain ────────────────────────────────────
    domain = domain_override.strip().lower() if domain_override else blueprint.get("domain", "")

    if domain:
        print(f"\n  Project domain : {CYAN}{domain}{RESET}")
        if domain_override and blueprint.get("domain") and blueprint["domain"] != domain:
            print(f"  {DIM}(LLM suggested '{blueprint['domain']}', overridden by --domain){RESET}")
    else:
        print(f"\n  Project domain : {DIM}none detected{RESET}")

    # ── Step 3: Load developer pool ───────────────────────────────
    print(f"\n  Loading pool from '{pool_dir}' …")
    pool = load_pool_from_features(pool_dir)

    if not pool:
        sys.exit(f"\n[ERROR] No developer features found in '{pool_dir}'.\n"
                 "Run extract_features_batch.py first.\n")

    # ── Step 4: Form team ─────────────────────────────────────────
    k     = _min_team_size(requirements)
    prefs = skill_preferences or {}

    print(f"\n  Forming team …")
    print(f"  Requirements : {requirements}")
    if prefs:
        print(f"  Skill prefs  :")
        for role, skills in prefs.items():
            print(f"    {role:<16} {', '.join(skills)}")
    if domain:
        print(f"  Domain       : {domain}")
    print(f"  Team size    : {k}")
    print(f"  Pool size    : {len(pool)}\n")

    teams = form_team(
        pool,
        requirements=requirements,
        skill_preferences=prefs,
        project_domain=domain,
        top_k=top_k,
        min_confidence=min_confidence,
    )

    if not teams:
        sys.exit("\n[ERROR] No valid team found. Try a larger pool or relax requirements.\n")

    # ── Step 5: Display ───────────────────────────────────────────
    for i, team in enumerate(teams, 1):
        label = "Best team" if i == 1 else f"Option {i}"
        print_team(team, title=label)
        if verbose:
            print_team_verbose(team)
        if explain:
            explanations = explain_team(team, pool)
            print_explain(team, explanations)

    if not teams[0].is_viable(min_confidence):
        print("\n  [warn] Best team has coverage gaps. Add more developers to the pool.")

    return teams


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Generate a team blueprint from a project description and form "
            "the optimal team from your developer pool."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  python project_to_team/main.py --project "A mobile fitness app for iOS and Android with AI coaching"

  python project_to_team/main.py \\
      --project "A fintech dashboard with REST API, React frontend, and fraud detection ML" \\
      --skills "Backend:python,django,postgresql" \\
      --skills "Frontend:react,typescript,tailwind" \\
      --top-k 3 --explain

  python project_to_team/main.py --project "..." --domain finance

Known domains: {', '.join(sorted(KNOWN_DOMAINS))}
        """,
    )
    p.add_argument("--project", "-p", type=str, default=None,
        help="Project description (if omitted, will prompt interactively)")
    p.add_argument("--model", "-m", type=str, default=DEFAULT_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_MODEL})")
    p.add_argument("--pool", type=str, default="output_features/",
        help="Directory of *_features.json files (default: output_features/)")
    p.add_argument("--skills", action="append", metavar="ROLE:skill1,skill2,...",
        help="Tech stack preferences per role. Repeatable.\n"
             "  e.g. --skills 'Backend:python,django' --skills 'Frontend:react,typescript'")
    p.add_argument("--domain", type=str, default="",
        help=f"Override the project domain detected by the LLM.\n"
             f"Known values: {', '.join(sorted(KNOWN_DOMAINS))}")
    p.add_argument("--top-k", type=int, default=1,
        help="Number of alternative teams to show (default: 1)")
    p.add_argument("--min-confidence", type=float, default=0.40,
        help="Coverage threshold below which a role is flagged (default: 0.40)")
    p.add_argument("--explain", action="store_true",
        help="Show each member's marginal contribution and replaceability")
    p.add_argument("--verbose", action="store_true",
        help="Show full per-developer probability and affinity breakdown")
    p.add_argument("--save", "-s", type=str, default=None,
        help="Save blueprint JSON to this file path")
    p.add_argument("--debug", action="store_true",
        help="Print raw LLM output before parsing")
    return p


def main() -> None:
    args = _build_parser().parse_args()

    # ── Validate domain override ──────────────────────────────────
    if args.domain:
        domain_lower = args.domain.strip().lower()
        if domain_lower not in KNOWN_DOMAINS:
            _build_parser().error(
                f"Unknown domain '{args.domain}'.\n"
                f"Known domains: {', '.join(sorted(KNOWN_DOMAINS))}"
            )
        args.domain = domain_lower

    # ── Check Ollama ──────────────────────────────────────────────
    print("Checking Ollama …", flush=True)
    running, available_models = ollama_client.check_ollama()

    if not running:
        print("\n[ERROR] Ollama is not running.")
        print("  1. Install : https://ollama.com/download  (or: brew install ollama)")
        print(f"  2. Pull    : ollama pull {args.model}")
        print("  3. Start   : ollama serve")
        print("  4. Re-run this script.\n")
        sys.exit(1)

    print(f"  Ollama is running. Available models: {available_models or '(none pulled yet)'}")
    args.model = ollama_client.resolve_model(args.model, available_models)

    # ── Get project description ───────────────────────────────────
    project_description = (args.project or "").strip() or prompt_for_description()
    if not project_description:
        sys.exit("No project description provided.")

    # ── Parse skill preferences ───────────────────────────────────
    skill_preferences = _parse_skills(args.skills) if args.skills else {}

    # ── Run pipeline ──────────────────────────────────────────────
    teams = run(
        project_description,
        model=args.model,
        pool_dir=args.pool,
        skill_preferences=skill_preferences,
        domain_override=args.domain,
        top_k=args.top_k,
        min_confidence=args.min_confidence,
        explain=args.explain,
        verbose=args.verbose,
        debug=args.debug,
    )

    if args.save and teams:
        blueprint = generate_blueprint(project_description, model=args.model)
        formatter.save_blueprint(blueprint, args.save)


if __name__ == "__main__":
    main()