

import re
from collections import Counter

from .text_utils import extract_years_experience


# Calibrated author-touch counts by mention strength
_LANG_AUTHOR_COUNTS = {
    "dominant":  800,   # most-mentioned language in the CV
    "strong":    400,   # mentioned 2+ times
    "mentioned": 150,   # mentioned once
}


def _years_to_author_count(years: int) -> int:
    """Map years-of-experience to an author-touch count."""
    if years >= 5: return 1000
    if years >= 3: return 700
    if years >= 2: return 500
    return 300


def detect_languages(
    text: str,
    langs_rate: list[str],
    langs_author: list[str],
    skills_text: str = "",
) -> Counter:

    # Deduplicate while preserving order
    all_langs = list(dict.fromkeys(langs_rate + langs_author))

    text_lower   = text.lower()
    skills_lower = skills_text.lower()
    years_exp    = extract_years_experience(text)
    raw_counts: Counter = Counter()

    for lang in all_langs:
        lang_lower = lang.lower()

        if " " in lang_lower:
            # Multi-word: substring match is safe
            body_count   = text_lower.count(lang_lower)
            skills_count = skills_lower.count(lang_lower)
        else:
            # Single word: require word boundary
            body_count   = len(re.findall(
                r"\b" + re.escape(lang_lower) + r"\b", text_lower
            ))
            skills_count = len(re.findall(
                r"\b" + re.escape(lang_lower) + r"\b", skills_lower
            ))

        # Skills section mentions count double
        weighted = body_count + skills_count
        if weighted > 0:
            raw_counts[lang] = weighted

    if not raw_counts:
        return Counter()

    # Convert raw counts → calibrated author-touch counts
    calibrated: Counter = Counter()
    max_count = max(raw_counts.values())

    # Common aliases for years-of-experience lookup
    _ALIAS_MAP = {
        "javascript": ["js", "javascript"],
        "typescript": ["ts", "typescript"],
        "python":     ["python", "py"],
    }

    for lang, count in raw_counts.items():
        lang_lower = lang.lower()

        # Check years-of-experience for this language (and its aliases)
        years = years_exp.get(lang_lower, 0)
        for canonical, aliases in _ALIAS_MAP.items():
            if lang_lower == canonical:
                for alias in aliases:
                    years = max(years, years_exp.get(alias, 0))

        if years > 0:
            calibrated[lang] = _years_to_author_count(years)
        elif count == max_count:
            calibrated[lang] = _LANG_AUTHOR_COUNTS["dominant"]
        elif count >= 2:
            calibrated[lang] = _LANG_AUTHOR_COUNTS["strong"]
        else:
            calibrated[lang] = _LANG_AUTHOR_COUNTS["mentioned"]

    return calibrated
