

import re
from collections import Counter


# ── Stoplist ──────────────────────────────────────────────────────────────────

# Words that appear in virtually every developer CV regardless of specialisation.
# They carry no role-discriminating signal and only dilute the classifier.
_CV_GENERIC_STOPLIST: frozenset = frozenset({
    # Universal bio words
    "engineer", "engineering", "software", "development", "computer",
    "currently", "working", "learning", "student", "experience",
    "technologies", "technology", "passion", "new", "like",
    # Boilerplate desc/topic words present in every repo description
    "developed", "created", "solutions", "time", "course",
    "projects", "tools", "information", "interface", "management",
    "language", "programming", "application", "design",
})


# ── Tokenizer ─────────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:

    if not text:
        return []
    return re.findall(r"[a-z0-9]*[a-z][a-z0-9]+", text.lower())


# ── BoW scoring ───────────────────────────────────────────────────────────────

def bow_scores(text: str, vocab_words: list[str], weight: float = 1.0) -> dict[str, float]:

    tokens = tokenize(text)
    if not tokens or not vocab_words:
        return {}

    token_counts  = Counter(tokens)
    MENTION_SCORES = {1: 0.06, 2: 0.10}
    DEFAULT_SCORE  = 0.14

    scores = {}
    for w in vocab_words:
        if w in _CV_GENERIC_STOPLIST:
            continue
        cnt = token_counts.get(w, 0)
        if cnt > 0:
            scores[w] = round(MENTION_SCORES.get(cnt, DEFAULT_SCORE) * weight, 4)

    return scores


# ── Years-of-experience extraction ───────────────────────────────────────────

_YEARS_PATTERN = re.compile(
    # "5 years of Python" / "3+ years React"
    r"(\d+)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(\w[\w\s+#]*?)(?:\s+experience)?(?:[,\.\n]|$)"
    r"|"
    # "Python (5 years)" / "React [3+ yrs]"
    r"(\w[\w\s+#]*?)\s*[\(\[]\s*(\d+)\+?\s*(?:years?|yrs?)[\)\]]",
    re.IGNORECASE,
)


def extract_years_experience(text: str) -> dict[str, int]:

    result = {}
    for m in _YEARS_PATTERN.finditer(text):
        if m.group(1) and m.group(2):
            years = int(m.group(1))
            name  = m.group(2).strip().lower()
        elif m.group(3) and m.group(4):
            years = int(m.group(4))
            name  = m.group(3).strip().lower()
        else:
            continue
        if 0 < years <= 30:
            result[name] = max(result.get(name, 0), years)
    return result
