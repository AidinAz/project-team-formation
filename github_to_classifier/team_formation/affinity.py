

from .models import Developer


_SKILL_ALIASES: dict[str, list[str]] = {
    # Languages
    "python":        ["python"],
    "javascript":    ["javascript", "js ("],
    "typescript":    ["typescript"],
    "java":          ["java ("],
    "go":            ["go (rate)", "go (author)", "golang"],
    "ruby":          ["ruby"],
    "php":           ["php"],
    "kotlin":        ["kotlin"],
    "swift":         ["swift"],
    "dart":          ["dart"],
    "rust":          ["rust"],
    "scala":         ["scala"],
    "elixir":        ["elixir"],
    "csharp":        ["c# (", "c#"],
    "cpp":           ["c++ (", "c++"],
    "r":             [" r (rate)", "r (author)"],
    # Frontend frameworks
    "react":         ["react-router", "react (topic)", "react (Bio)", "reactjs"],
    "vue":           ["vue-router", "vue (topic)", "vuejs"],
    "angular":       ["angular (dep.)", "angular (topic)"],
    "svelte":        ["svelte", "webpack-cli"],
    "nextjs":        ["next.js"],
    "nuxt":          ["nuxt.js"],
    "tailwind":      ["tailwindcss"],
    "bootstrap":     ["bootstrap (dep.)"],
    "redux":         ["redux-thunk", "redux ("],
    # Backend frameworks
    "django":        ["django (dep.)", "django ("],
    "flask":         ["flask (dep.)", "flask ("],
    "rails":         ["rails_12factor", "rails ("],
    "spring":        ["spring (dep.)", "spring ("],
    "express":       ["express-graphql", "express ("],
    "laravel":       ["laravel-mix", "laravel ("],
    "nestjs":        ["express-graphql"],
    "sinatra":       ["sinatra (dep.)"],
    "fastapi":       ["fastapi (dep.)", "uvicorn (dep.)", "pydantic (dep.)"],
    "pydantic":      ["pydantic (dep.)", "pydantic-settings (dep.)"],
    # Databases
    "postgresql":    ["node-postgres", "postgresql", "psycopg2"],
    "mysql":         ["mysql (dep.)", "mysql ("],
    "mongodb":       ["mongoose (dep.)", "mongodb ("],
    "redis":         ["node-redis", "redis ("],
    "sqlite":        ["node-sqlite3", "sqlite"],
    "elasticsearch": ["elasticsearch (dep.)", "opensearch"],
    # Mobile
    "android":       ["android", "kotlin"],
    "ios":           ["swift", "objective-c", "ios ("],
    "flutter":       ["capacitor (dep.)", "flutter"],
    "reactnative":   ["react-native (dep.)"],
    # DevOps / infra
    "docker":        ["dockerfile (author)", "docker (topic)", "docker (desc.)"],
    "kubernetes":    ["kubernetes (topic)", "kubernetes (desc.)"],
    "terraform":     ["hcl (rate)", "terraform (topic)"],
    "ansible":       ["ansible (topic)"],
    "aws":           ["aws (topic)", "aws (desc.)", "boto3"],
    "linux":         ["shell (rate)", "shell (author)", "linux (topic)"],
    "ci":            ["ci (topic)"],
    # Data science / ML
    "tensorflow":    ["tensorflow (dep.)"],
    "pytorch":       ["torch (dep.)", "torchvision (dep.)", "torchaudio (dep.)", "pytorch"],
    "sklearn":       ["scikit-learn (dep.)", "sklearn (dep.)", "scikit"],
    "pandas":        ["pandas (dep.)", "pandas"],
    "numpy":         ["numpy (dep.)", "numpy"],
    "jupyter":       ["jupyter (dep.)", "notebook (dep.)", "jupyter notebook"],
    "keras":         ["keras (dep.)"],
    "scipy":         ["scipy (dep.)"],
    "matplotlib":    ["matplotlib (dep.)"],
    "spark":         ["spark (topic)", "spark (desc.)"],
    # Tools
    "graphql":       ["graphql-tag", "graphql ("],
    "webpack":       ["webpack-cli (dep.)"],
    "jest":          ["jest (dep.)"],
    "pytest":        ["pytest (dep.)"],
    "docker_compose":["docker (topic)"],
}


def compute_skill_affinity(dev: Developer, skills: list[str]) -> float:

    if not skills or not dev.features:
        return 1.0  # no preference or no features → no penalty

    feat_keys_lower = [k.lower() for k in dev.features.keys()]
    matched = 0

    for skill in skills:
        skill_lower = skill.lower().replace("-", "").replace(".", "").replace(" ", "")
        search_patterns = _SKILL_ALIASES.get(skill_lower, [skill_lower])

        found = False
        for pattern in search_patterns:
            for feat_key in feat_keys_lower:
                if pattern.lower() in feat_key:
                    found = True
                    break
            if found:
                break

        if found:
            matched += 1

    ratio = matched / len(skills)
    return round(0.3 + 0.7 * ratio, 4)


def apply_skill_affinity(base_prob: float, affinity: float) -> float:

    return round(min(base_prob * (0.5 + 0.5 * affinity), 1.0), 6)