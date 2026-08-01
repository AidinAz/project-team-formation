

import re

_SKILLS_KEYWORDS = [
    "skills", "technical skills", "technologies", "tech stack",
    "tools", "programming languages", "competencies", "competence",
    "expertise", "proficiency", "proficient", "frameworks",
    "strong knowledge", "working knowledge",
]

_OTHER_SECTION_KEYWORDS = [
    "experience", "education", "projects", "work history",
    "employment", "certifications", "awards", "publications",
    "summary", "objective", "profile", "volunteering",
    "languages", "courses", "certificates",
]


def extract_skills_text(text: str) -> str:

    lines = text.split("\n")
    candidate_positions = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if len(stripped) > 80:
            continue
        stripped_lower = re.sub(r'[_\-–\s:]+', ' ', stripped.lower()).strip()
        for kw in _SKILLS_KEYWORDS:
            if (stripped_lower == kw
                    or stripped_lower.startswith(kw + " ")
                    or stripped_lower.startswith(kw + ":")):
                offset = sum(len(l) + 1 for l in lines[:i])
                candidate_positions.append(offset)
                break

    if not candidate_positions:
        # Fallback: substring search anchored to line start
        text_lower = text.lower()
        for kw in ["skills", "strong knowledge", "technical skills"]:
            for m in re.finditer(r'(?:^|\n)\s*' + re.escape(kw), text_lower):
                candidate_positions.append(m.start())

    if not candidate_positions:
        return ""

    # Use the LAST candidate — real skills section is near the end of most CVs
    skills_start = max(candidate_positions)
    search_from  = skills_start + 10
    skills_end   = len(text)
    text_lower   = text.lower()

    for kw in _OTHER_SECTION_KEYWORDS:
        for m in re.finditer(r'(?:^|\n)\s*' + re.escape(kw), text_lower[search_from:]):
            idx = search_from + m.start()
            if idx < skills_end:
                skills_end = idx
            break

    return text[skills_start:skills_end].strip()
