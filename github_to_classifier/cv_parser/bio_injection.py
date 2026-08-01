
import re

_ROLE_BIO_INJECTIONS: dict[str, list[tuple[str, float]]] = {
    # ── Frontend ──────────────────────────────────────────────────
    "frontend developer":   [("frontend (Bio)", 0.50)],
    "frontend engineer":    [("frontend (Bio)", 0.50)],
    "front-end developer":  [("frontend (Bio)", 0.50)],
    "front-end engineer":   [("frontend (Bio)", 0.50)],
    "front end developer":  [("frontend (Bio)", 0.50)],
    "frontend":             [("frontend (Bio)", 0.40)],
    "front-end":            [("frontend (Bio)", 0.40)],
    "react developer":      [("react (Bio)", 0.45), ("frontend (Bio)", 0.35)],
    "react engineer":       [("react (Bio)", 0.45), ("frontend (Bio)", 0.35)],
    "vue developer":        [("web (Bio)", 0.35),   ("frontend (Bio)", 0.35)],
    "angular developer":    [("web (Bio)", 0.35),   ("frontend (Bio)", 0.35)],
    "ui developer":         [("ui (Bio)", 0.40),    ("frontend (Bio)", 0.35)],
    "ux developer":         [("ux (Bio)", 0.40),    ("frontend (Bio)", 0.30)],
    "ui/ux":                [("ui (Bio)", 0.35),    ("ux (Bio)", 0.35)],
    # ── Full-stack ────────────────────────────────────────────────
    "full stack developer":  [("frontend (Bio)", 0.35), ("backend (Bio)", 0.35)],
    "full stack engineer":   [("frontend (Bio)", 0.35), ("backend (Bio)", 0.35)],
    "full-stack developer":  [("frontend (Bio)", 0.35), ("backend (Bio)", 0.35)],
    "full-stack engineer":   [("frontend (Bio)", 0.35), ("backend (Bio)", 0.35)],
    "full stack":            [("frontend (Bio)", 0.30), ("backend (Bio)", 0.30)],
    "full-stack":            [("frontend (Bio)", 0.30), ("backend (Bio)", 0.30)],
    "fullstack":             [("frontend (Bio)", 0.30), ("backend (Bio)", 0.30)],
    "mern":                  [("frontend (Bio)", 0.35), ("backend (Bio)", 0.35)],
    "mean stack":            [("frontend (Bio)", 0.30), ("backend (Bio)", 0.35)],
    "mean":                  [("frontend (Bio)", 0.25), ("backend (Bio)", 0.30)],
    # ── Backend ───────────────────────────────────────────────────
    "backend developer":    [("backend (Bio)", 0.50)],
    "backend engineer":     [("backend (Bio)", 0.50)],
    "back-end developer":   [("backend (Bio)", 0.50)],
    "back-end engineer":    [("backend (Bio)", 0.50)],
    "backend":              [("backend (Bio)", 0.40)],
    "back-end":             [("backend (Bio)", 0.40)],
    "server side":          [("backend (Bio)", 0.35)],
    "server-side":          [("backend (Bio)", 0.35)],
    # ── Mobile ────────────────────────────────────────────────────
    "android developer":    [("android (Bio)", 0.50), ("mobile (Bio)", 0.40)],
    "ios developer":        [("ios (Bio)", 0.50),     ("mobile (Bio)", 0.40)],
    "mobile developer":     [("mobile (Bio)", 0.50)],
    "mobile engineer":      [("mobile (Bio)", 0.50)],
    "flutter developer":    [("mobile (Bio)", 0.45)],
    "react native":         [("mobile (Bio)", 0.40)],
    # ── DevOps ────────────────────────────────────────────────────
    "devops engineer":      [("devops (Bio)", 0.55)],
    "site reliability":     [("devops (Bio)", 0.45)],
    "sre":                  [("devops (Bio)", 0.45)],
    "platform engineer":    [("devops (Bio)", 0.40)],
    "cloud engineer":       [("devops (Bio)", 0.40), ("cloud (Bio)", 0.40)],
    "infrastructure":       [("devops (Bio)", 0.35), ("cloud (Bio)", 0.30)],
    "devops":               [("devops (Bio)", 0.45)],
    # ── DataScientist ─────────────────────────────────────────────
    "data scientist":       [("scientist (Bio)", 0.55), ("data (Bio)", 0.45)],
    "data science":         [("science (Bio)", 0.50),   ("data (Bio)", 0.40)],
    "machine learning engineer": [("machine (Bio)", 0.50), ("learning (Bio)", 0.45)],
    "ml engineer":          [("machine (Bio)", 0.50), ("learning (Bio)", 0.45)],
    "ai engineer":          [("backend (Bio)", 0.25)],  # AI engineers build systems, not DS research
    "deep learning":        [("machine (Bio)", 0.40), ("learning (Bio)", 0.40)],
    "machine learning":     [("machine (Bio)", 0.40), ("learning (Bio)", 0.35)],
    "data analyst":         [("data (Bio)", 0.45),    ("science (Bio)", 0.35)],
    "data engineer":        [("data (Bio)", 0.40),    ("backend (Bio)", 0.30)],
}


_CONTEXT_SENSITIVE: frozenset = frozenset({
    "data scientist", "data science", "machine learning engineer",
    "ml engineer", "ai engineer", "deep learning", "machine learning",
    "data analyst", "data engineer",
})

_ROLE_WORDS    = r'(?:developer|engineer|scientist|analyst|architect|lead|manager|intern|specialist|consultant)'
_FRAMING_WORDS = r'(?:senior|junior|lead|associate|principal|staff|chief|head|graduate)'


def _in_role_context(phrase: str, text_lower: str) -> bool:

    # Context 1: phrase followed by a role word (up to 3 words between)
    if re.search(re.escape(phrase) + r'(?:\s+\w+){0,3}\s+' + _ROLE_WORDS, text_lower):
        return True

    # Context 2: framing word preceding the phrase
    if re.search(_FRAMING_WORDS + r'\s+(?:\w+\s+){0,2}' + re.escape(phrase), text_lower):
        return True

    # Context 3: short line containing the phrase and a role indicator
    for line in text_lower.split('\n'):
        line = line.strip()
        if len(line) < 60 and phrase in line:
            if re.search(_ROLE_WORDS, line) or re.search(r'\bat\b|\b@\b', line):
                return True

    return False


def inject_bio_signals(
    text: str,
    model_feature_cols: list[str],
    features: dict,
) -> None:

    text_lower = text.lower()

    for phrase, injections in sorted(_ROLE_BIO_INJECTIONS.items(), key=lambda x: -len(x[0])):
        if phrase not in text_lower:
            continue
        if phrase in _CONTEXT_SENSITIVE and not _in_role_context(phrase, text_lower):
            continue
        for col, score in injections:
            if col in model_feature_cols:
                features[col] = max(features.get(col, 0), score)
