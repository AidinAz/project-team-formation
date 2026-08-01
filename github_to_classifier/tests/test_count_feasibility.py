"""
test_count_feasibility.py
-------------------------
Unit tests for _count_satisfied — the matching-based count-feasibility
predicate (Eq. 3.14). Verifies that role multiplicities are checked under an
exclusive-assignment model (one developer fills at most one role slot), so a
developer can never be double-counted across roles.

Run:
    python tests/test_count_feasibility.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from team_formation.models import Developer
from team_formation.search import _count_satisfied


def dev(name: str, **probs: float) -> Developer:
    """Developer whose qualification is driven purely by role probability.

    With no skill_preferences and no project_domain, the adjusted probability
    equals the raw role probability, so the 0.30 qualification threshold acts
    directly on the values given here.
    """
    return Developer(name=name, probs=probs)


PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
_failures = 0


def check(label: str, got: bool, expected: bool) -> None:
    global _failures
    ok = got == expected
    if not ok:
        _failures += 1
    print(f"  [{PASS if ok else FAIL}] {label} (got={got}, expected={expected})")


# --- 1. Straightforward feasible team --------------------------------------
# Backend:2 + Frontend:1, with two distinct backend devs and one frontend dev.
check(
    "feasible: 2 backend + 1 frontend, three distinct qualified devs",
    _count_satisfied(
        [dev("a", Backend=0.9), dev("b", Backend=0.9), dev("c", Frontend=0.9)],
        {"Backend": 2, "Frontend": 1}, {}, "",
    ),
    True,
)

# --- 2. Cross-role collision the OLD code wrongly accepted ------------------
# Backend:1 + DevOps:1. Only one developer qualifies, and they qualify for
# BOTH roles; the second developer qualifies for neither. Under exclusive
# assignment one person cannot fill two slots -> infeasible. The previous
# per-role independent counter skipped count-1 roles entirely and returned True.
check(
    "infeasible: single dev qualifies for both single-count roles (collision)",
    _count_satisfied(
        [dev("a", Backend=0.9, DevOps=0.9), dev("b", Backend=0.1, DevOps=0.1)],
        {"Backend": 1, "DevOps": 1}, {}, "",
    ),
    False,
)

# --- 3. Hall violation on a multi-count role -------------------------------
# Backend:2 but only one developer clears the threshold for Backend.
check(
    "infeasible: Backend:2 with only one qualified backend dev",
    _count_satisfied(
        [dev("a", Backend=0.9), dev("b", Backend=0.1), dev("c", Frontend=0.9)],
        {"Backend": 2}, {}, "",
    ),
    False,
)

# --- 4. Augmenting path required (shared qualification, still feasible) -----
# Backend:1 + DevOps:1. Dev a qualifies for both; dev b only for Backend.
# A correct matcher assigns b->Backend and a->DevOps (an augmenting step),
# so the team IS feasible.
check(
    "feasible: augmenting path reassigns shared dev to free the slot",
    _count_satisfied(
        [dev("a", Backend=0.9, DevOps=0.9), dev("b", Backend=0.9, DevOps=0.1)],
        {"Backend": 1, "DevOps": 1}, {}, "",
    ),
    True,
)

# --- 5. Team too small to fill all slots -----------------------------------
check(
    "infeasible: fewer developers than required slots",
    _count_satisfied(
        [dev("a", Backend=0.9, DevOps=0.9)],
        {"Backend": 1, "DevOps": 1}, {}, "",
    ),
    False,
)

# --- 6. Empty requirements is trivially satisfiable ------------------------
check(
    "feasible: empty requirements map",
    _count_satisfied([dev("a", Backend=0.9)], {}, {}, ""),
    True,
)


if _failures:
    print(f"\n{_failures} test(s) failed.")
    sys.exit(1)
print("\nAll count-feasibility tests passed.")
