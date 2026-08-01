

import json
from collections import Counter

BOLD  = "\033[1m"
RESET = "\033[0m"
CYAN  = "\033[96m"
DIM   = "\033[2m"

ROLE_ICONS = {
    "Backend":       "⚙️ ",
    "Frontend":      "🖥️ ",
    "Mobile":        "📱",
    "DevOps":        "🚀",
    "DataScientist": "📊",
}


def print_results(
    username: str,
    predicted: list[str],
    probs: dict[str, float],
    profile_data: dict,
) -> None:
    W = 60
    print(f"\n{'═' * W}")
    print(f"  CLASSIFICATION RESULT  —  @{username}")
    print(f"{'═' * W}")

    if predicted:
        print(f"\n  Predicted roles : {', '.join(predicted)}")
    else:
        print("\n  Predicted roles : (none above threshold)")

    print("\n  Role probabilities:")
    for role, prob in probs.items():
        bar  = "█" * int(prob * 25)
        flag = " ◀" if role in predicted else ""
        print(f"    {role:<16} {prob:>6.1%}  {bar}{flag}")

    print(f"\n{'─' * W}")
    print(f"  Data collected from {profile_data.get('total_repos', 0)} repos:")

    total_files         = sum(profile_data.get("lang_files",   Counter()).values())
    total_commit_touches= sum(profile_data.get("lang_commits", Counter()).values())
    total_deps          = len(profile_data.get("dependencies", set()))

    print(f"    {total_files:>7,} language-tagged files (popularity-weighted)")
    print(f"    {total_commit_touches:>7,} author commit file-touches (50 SHA sample)")
    print(f"    {total_deps:>7,} unique dependencies detected")

    lc = profile_data.get("lang_commits", Counter())
    if lc:
        print("\n  Top languages (by author commit touches):")
        for lang, cnt in lc.most_common(6):
            print(f"    {lang:<20} {cnt:>5,} touches")

    # Print detected domain scores if present in profile data
    domain_scores = profile_data.get("domain_scores", {})
    if domain_scores:
        top = sorted(domain_scores.items(), key=lambda x: -x[1])[:5]
        print(f"\n  Domain signals detected:")
        for domain, score in top:
            bar = "█" * round(score * 15)
            print(f"    {domain:<16} {score:.2f}  {DIM}{bar}{RESET}")

    print(f"{'═' * W}\n")


def print_blueprint(blueprint: dict) -> None:
    """
    Print a formatted summary of the LLM-generated team blueprint.

    Expected blueprint structure:
        {
            "team_size": 3,
            "domain": "health",        # may be "" if not detected
            "roles": [
                {"role": "Backend",  "count": 2},
                {"role": "Frontend", "count": 1},
            ]
        }
    """
    W = 60
    print(f"\n{'═' * W}")
    print(f"  {BOLD}TEAM BLUEPRINT{RESET}")
    print(f"{'═' * W}")

    domain = blueprint.get("domain", "")
    if domain:
        print(f"  Domain     : {CYAN}{domain}{RESET}")

    print(f"  Team size  : {blueprint.get('team_size', '?')}")
    print(f"\n  Roles:")
    for entry in blueprint.get("roles", []):
        role  = entry.get("role", "?")
        count = entry.get("count", 1)
        icon  = ROLE_ICONS.get(role, "  ")
        plural = "s" if count > 1 else ""
        print(f"    {icon}  {role:<16} × {count}  engineer{plural}")

    print(f"{'═' * W}")


def save_blueprint(blueprint: dict, path: str) -> None:
    """Write the blueprint dict to a JSON file."""
    with open(path, "w") as f:
        json.dump(blueprint, f, indent=2)
    print(f"  Blueprint saved → {path}")