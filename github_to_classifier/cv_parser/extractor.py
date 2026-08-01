

from .reader import read_cv
from .sections import extract_skills_text
from .text_utils import bow_scores
from .languages import detect_languages
from .dependencies import detect_dependencies
from .bio_injection import inject_bio_signals


def extract_cv_features(
    cv_path: str,
    vocab: dict,
    model_feature_cols: list[str],
) -> dict:

    # ── Step 1: Read ──────────────────────────────────────────────
    text = read_cv(cv_path)

    # ── Step 2: Section detection ─────────────────────────────────
    skills_text = extract_skills_text(text)
    if skills_text:
        print(f"  CV sections: skills section detected ({len(skills_text)} chars)", flush=True)
    else:
        print(f"  CV sections: no skills section found — using full text", flush=True)

    features: dict = {}

    # ── Step 3: BoW text features ─────────────────────────────────

    for word, score in bow_scores(skills_text, vocab["desc_words"], weight=1.5).items():
        col = f"{word} (desc.)"
        features[col] = max(features.get(col, 0), score)

    for word, score in bow_scores(text, vocab["desc_words"], weight=1.0).items():
        col = f"{word} (desc.)"
        features[col] = max(features.get(col, 0), score)

    for word, score in bow_scores(skills_text, vocab["topic_words"], weight=1.5).items():
        col = f"{word} (topic)"
        features[col] = max(features.get(col, 0), score)

    for word, score in bow_scores(text, vocab["topic_words"], weight=1.0).items():
        col = f"{word} (topic)"
        features[col] = max(features.get(col, 0), score)

    # ── Step 4: Language detection ────────────────────────────────
    lang_mentions = detect_languages(
        text,
        vocab.get("langs_rate", []),
        vocab.get("langs_author", []),
        skills_text=skills_text,
    )
    for lang, count in lang_mentions.items():
        col = f"{lang} (author)"
        if col in model_feature_cols:
            features[col] = features.get(col, 0) + count
        col_total = f"{lang} (total)"
        if col_total in model_feature_cols:
            features[col_total] = features.get(col_total, 0) + int(count * 0.3)

    # ── Step 5: Dependency / tool detection ───────────────────────
    matched_deps = detect_dependencies(text, vocab["deps"], skills_text=skills_text)
    for dep, score in matched_deps.items():
        features[f"{dep} (dep.)"] = score

    # ── Step 6: Role-identity bio injection ───────────────────────
    inject_bio_signals(text, model_feature_cols, features)

    # ── Diagnostics ───────────────────────────────────────────────
    n_langs = len(lang_mentions)
    n_deps  = len(matched_deps)
    n_bio   = sum(1 for k in features if k.endswith("(Bio)") and features[k] > 0)
    print(
        f"  CV features: {len(features)} non-zero "
        f"({n_deps} deps, {n_langs} languages, {n_bio} bio signals)",
        flush=True,
    )
    if lang_mentions:
        lang_str = ", ".join(
            f"{l}={c}"
            for l, c in sorted(lang_mentions.items(), key=lambda x: -x[1])[:6]
        )
        print(f"  Languages: {lang_str}", flush=True)

    # ── Step 7: Align to model column order ───────────────────────
    return {col: features.get(col, 0) for col in model_feature_cols}
