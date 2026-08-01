"""
prompt_builder.py
-----------------
Constructs the LLM prompt from a project description.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ROLE_DESCRIPTIONS
from team_formation.domain_affinity import KNOWN_DOMAINS

_SYSTEM_PROMPT = """\
You are a senior engineering team architect. Analyze a project description and \
return ONLY a JSON object — no markdown, no explanation, no code fences.

Exact structure:
{
  "team_size": <number>,
  "domain": "<domain or null>",
  "roles": [
    {
      "role": "<role name>",
      "count": <number>
    }
  ]
}

Only use roles from this list: Backend, Frontend, Mobile, DevOps, DataScientist.

STRICT RULES — follow exactly:
- Only include a role if the project description explicitly requires it.
- If the description says "web platform", "web app", or "dashboard", do NOT include Mobile.
- Mobile is only included when the description explicitly mentions iOS, Android, a mobile app, or cross-platform mobile.
- Do not infer or assume requirements that are not stated.
- For "domain": pick the single best-matching domain from the allowed list, or null if none fits.
Nothing else — just the JSON.\
"""


def build(project_description: str) -> str:
    """Return the full prompt string for the given *project_description*."""
    role_list = "\n".join(
        f"  - {role}: {desc}" for role, desc in ROLE_DESCRIPTIONS.items()
    )
    domain_list = ", ".join(sorted(KNOWN_DOMAINS))
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"Available roles and what they cover:\n{role_list}\n\n"
        f"Allowed domain values: {domain_list}\n\n"
        f'Project description:\n"""{project_description}"""\n\n'
        "Respond with JSON only:"
    )