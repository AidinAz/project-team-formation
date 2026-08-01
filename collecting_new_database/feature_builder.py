

import re
import math
from collections import Counter


# ── Text helpers ──────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:

    if not text:
        return []
    return re.findall(r"[a-z0-9]*[a-z][a-z0-9]+", text.lower())


def bow_scores(text: str, vocab_words: list[str]) -> dict[str, float]:

    tokens = tokenize(text)
    if not tokens or not vocab_words:
        return {}

    token_counts = Counter(tokens)
    n_tokens     = len(tokens)
    vocab_set    = set(vocab_words)

    scores = {
        word: token_counts[word] / n_tokens
        for word in vocab_set
        if token_counts.get(word, 0) > 0
    }
    if not scores:
        return {}

    # L2-normalise
    norm = math.sqrt(sum(v * v for v in scores.values())) or 1.0
    return {w: round(v / norm, 6) for w, v in scores.items()}


# ── Popularity weight ─────────────────────────────────────────────────────────

def _popularity_weight(stars: int, forks: int) -> float:

    raw = 1.0 + math.log10(1 + stars + forks * 0.5)
    return min(raw, 3.0)



def compute_domain_scores(text: str) -> dict[str, float]:

    try:
        from team_formation.domain_affinity import DOMAIN_KEYWORDS
    except ImportError:
        # Fallback: if team_formation package isn't on the path yet,
        # import from the sibling file directly.
        import importlib.util, os
        spec = importlib.util.spec_from_file_location(
            "domain_affinity",
            os.path.join(os.path.dirname(__file__), "team_formation", "domain_affinity.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        DOMAIN_KEYWORDS = mod.DOMAIN_KEYWORDS

    text_lower = text.lower()
    scores: dict[str, float] = {}

    for domain, keywords in DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in text_lower)
        if hits > 0:
            scores[domain] = round(min(hits / len(keywords), 1.0), 4)

    return scores


# ── Feature vector builder ────────────────────────────────────────────────────

def build_feature_vector(
    profile_data: dict,
    vocab: dict,
    model_feature_cols: list[str],
) -> dict:

    features: dict = {}

    bio          = profile_data.get("bio", "")         or ""
    all_descs    = profile_data.get("all_descs", "")   or ""
    all_topics   = profile_data.get("all_topics", "")  or ""
    all_names    = profile_data.get("all_names", "")   or ""
    all_readmes  = profile_data.get("all_readmes", "") or ""
    all_commits  = profile_data.get("all_commits", "") or ""
    lang_bytes   = profile_data.get("lang_bytes",   Counter())
    lang_files   = profile_data.get("lang_files",   Counter())
    lang_commits = profile_data.get("lang_commits",  Counter())
    dependencies = profile_data.get("dependencies",  Counter())  # always Counter

    # ── Bio ───────────────────────────────────────────────────────
    for word, score in bow_scores(bio, vocab["bio_words"]).items():
        features[f"{word} (Bio)"] = score

    # ── Repo descriptions ─────────────────────────────────────────
    for word, score in bow_scores(all_descs, vocab["desc_words"]).items():
        features[f"{word} (desc.)"] = score

    # ── Topics ────────────────────────────────────────────────────
    for word, score in bow_scores(all_topics, vocab["topic_words"]).items():
        features[f"{word} (topic)"] = score

    # ── Repo names ────────────────────────────────────────────────
    for word, score in bow_scores(all_names, vocab["name_words"]).items():
        features[f"{word} (name)"] = score

    # ── READMEs: desc + topic vocabs, max-merged (no discount) ───
    # READMEs are longer and richer than descriptions.  max() prevents
    # a word that scores in both vocabs from being double-counted.
    for word, score in bow_scores(all_readmes, vocab["desc_words"]).items():
        col = f"{word} (desc.)"
        features[col] = max(features.get(col, 0.0), score)

    for word, score in bow_scores(all_readmes, vocab["topic_words"]).items():
        col = f"{word} (topic)"
        features[col] = max(features.get(col, 0.0), score)

    # ── Commit messages: full weight, max-merged ──────────────────
    # "add Dockerfile", "train BERT model", "fix Kubernetes deploy" are
    # highly diagnostic.  Full weight (was 0.6×) + max() merge so commits
    # can surface a signal that descriptions miss entirely.
    for word, score in bow_scores(all_commits, vocab["desc_words"]).items():
        col = f"{word} (desc.)"
        features[col] = max(features.get(col, 0.0), score)

    # ── Language: rate from byte counts (/languages API) ─────────
    total_bytes = max(sum(lang_bytes.values()), 1)
    for lang in vocab["langs_rate"]:
        rate = lang_bytes.get(lang, 0) / total_bytes
        if rate > 0:
            features[f"{lang} (rate)"] = round(rate, 6)

    # ── Language: author commit touches (50 SHA sample) ───────────
    for lang in vocab["langs_author"]:
        count = lang_commits.get(lang, 0)
        if count > 0:
            features[f"{lang} (author)"] = count

    # ── Language: file counts (tree walk) ─────────────────────────
    for lang in vocab["langs_total"]:
        count = lang_files.get(lang, 0)
        if count > 0:
            features[f"{lang} (total)"] = count

    # ── Dependencies ──────────────────────────────────────────────
    # dependencies is always a Counter: dep_name → number of repos it appears in.
    total_repos = max(profile_data.get("total_repos", 1), 1)
    for dep in vocab["deps"]:
        count = dependencies.get(dep, 0) or dependencies.get(dep.lower(), 0)
        if count:
            features[f"{dep} (dep.)"] = round(count / total_repos, 4)

    # ── Domain scores (not a model feature — stored separately) ───
    # Concatenate all free text for domain keyword scanning.
    # Names and commit messages are excluded: repo names ("fitness-tracker")
    # are useful but commit messages ("fix typo in README") are too noisy.
    domain_text = " ".join([bio, all_descs, all_topics, all_readmes])
    domain_scores = compute_domain_scores(domain_text)
    if domain_scores:
        features["domain_scores"] = domain_scores

    # ── Align to model's exact column order ───────────────────────
    # domain_scores is not in model_feature_cols — it passes through
    # as an extra key alongside the aligned vector.
    aligned = {col: features.get(col, 0) for col in model_feature_cols}
    if domain_scores:
        aligned["domain_scores"] = domain_scores
    return aligned


# ── Feature merger ────────────────────────────────────────────────────────────


def merge_features(
    github_features: dict,
    cv_features: dict,
) -> dict:

    CV_TEXT_MIN = 0.10

    # ── domain_scores: merge by max, then exclude from flat loop ──
    gh_domains = github_features.get("domain_scores", {})
    cv_domains = cv_features.get("domain_scores", {})
    merged_domains: dict[str, float] = {}
    for domain in set(gh_domains) | set(cv_domains):
        merged_domains[domain] = max(
            gh_domains.get(domain, 0.0),
            cv_domains.get(domain, 0.0),
        )

    merged: dict = {}
    all_cols = (set(github_features) | set(cv_features)) - {"domain_scores"}

    for col in all_cols:
        gh_val = github_features.get(col, 0)
        cv_val = cv_features.get(col, 0)

        if col.endswith("(author)") or col.endswith("(total)"):
            # Language counts: always additive
            merged[col] = float(gh_val) + float(cv_val)

        elif col.endswith("(dep.)"):
            # Dep scores (calibrated floats): always merge
            gh_f = float(gh_val)
            cv_f = float(cv_val)
            w = 1.0 if gh_f == 0 else 0.4
            merged[col] = round(gh_f + cv_f * w, 4)

        else:
            gh_f = float(gh_val)
            cv_f = float(cv_val)
            # Drop single-mention CV noise; only merge confident signals
            if cv_f < CV_TEXT_MIN:
                merged[col] = gh_f
            else:
                w = 1.0 if gh_f == 0 else 0.4
                merged[col] = round(gh_f + cv_f * w, 6)

    if merged_domains:
        merged["domain_scores"] = merged_domains

    return merged