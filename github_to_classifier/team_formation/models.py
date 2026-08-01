

from dataclasses import dataclass, field
from typing import Optional

ROLES = ["Backend", "Frontend", "Mobile", "DevOps", "DataScientist"]


@dataclass
class Developer:
    """A developer in the pool with their role probability vector."""
    name: str
    probs: dict[str, float]
    features: dict = field(default_factory=dict)  # raw feature vector for skill affinity


    def prob(self, role: str) -> float:
        return float(self.probs.get(role, 0.0))

    def domain_score(self, domain: str) -> float:
        """Return the pre-computed domain affinity score in [0, 1], or 0.0."""
        return float(
            self.features.get("domain_scores", {}).get(domain.lower(), 0.0)
        )


@dataclass
class TeamResult:
    """Result of a team formation run."""
    members: list[Developer]
    coverage: dict[str, float]           # base team-level coverage per role
    adjusted_coverage: dict[str, float]  # coverage after skill + domain affinity adjustment
    team_score: float                    # geometric mean of adjusted_coverage
    weakest_role: tuple[str, float]      # (role_name, coverage_prob)
    gaps: list[str]                      # roles below min_confidence threshold
    skill_preferences: dict[str, list[str]] = field(default_factory=dict)
    affinities: dict[str, dict[str, float]] = field(default_factory=dict)  # dev→role→affinity
    project_domain: str = ""             # domain used during formation (empty = none)
    domain_affinities: dict[str, float] = field(default_factory=dict)      # dev→domain_affinity

    def is_viable(self, threshold: float = 0.40) -> bool:
        return len(self.gaps) == 0

    def summary(self) -> str:
        names = ", ".join(f"@{d.name}" for d in self.members)
        return f"{names}  (score={self.team_score:.3f})"


@dataclass
class MemberExplanation:
    """Explanation of one developer's contribution to their team."""
    developer: Developer
    marginal_drops: dict[str, float]  # coverage drop per role if this dev is removed
    primary_role: str                 # role they contribute most to
    score_without: float              # team score without this person
    score_drop: float                 # how much team score falls if removed
    best_replacement: Optional[str]   # best substitute name from pool
    replacement_score: float          # team score with best substitute
    is_replaceable: bool              # True if replacement is within 5% of original