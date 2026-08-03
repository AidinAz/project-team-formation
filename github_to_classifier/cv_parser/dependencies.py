

import re

_CV_DEP_ALIASES: dict[str, str] = {
    # ── Frontend / JS ─────────────────────────────────────────────
    "react native":    "react-native",
    "expo":            "react-native",
    "react":           "react-router",
    "react.js":        "react-router",
    "reactjs":         "react-router",
    "vue":             "vue-router",
    "vuejs":           "vue-router",
    "vue.js":          "vue-router",
    "angular":         "angular",
    "svelte":          "webpack-cli",
    "sveltekit":       "webpack-cli",
    "next.js":         "next.js",
    "nextjs":          "next.js",
    "nuxt":            "nuxt.js",
    "nuxtjs":          "nuxt.js",
    "gatsby":          "gatsby",
    "remix":           "next.js",
    "astro":           "webpack-cli",
    "express":         "express-graphql",
    "expressjs":       "express-graphql",
    "express.js":      "express-graphql",
    "nestjs":          "express-graphql",
    "nest.js":         "express-graphql",
    "hapi":            "express-graphql",
    "koa":             "express-graphql",
    "fastify":         "express-graphql",
    "graphql":         "graphql-tag",
    "apollo":          "apollo-client",
    "webpack":         "webpack-cli",
    "vite":            "webpack-cli",
    "rollup":          "webpack-cli",
    "esbuild":         "webpack-cli",
    "parcel":          "webpack-cli",
    "jest":            "jest",
    "vitest":          "jest",
    "cypress":         "cypress",
    "playwright":      "cypress",
    "storybook":       "webpack-cli",
    "electron":        "electron",
    "tailwind":        "tailwindcss",
    "tailwindcss":     "tailwindcss",
    "bootstrap":       "bootstrap",
    "jquery":          "jquery",
    "d3":              "d3",
    "d3.js":           "d3",
    "redux":           "redux-thunk",
    "mobx":            "redux-thunk",
    "zustand":         "redux-thunk",
    "axios":           "axios",
    "typescript":      "awesome-typescript-loader",
    # ── Backend / Python ──────────────────────────────────────────
    "django":          "django",
    "flask":           "flask",
    "fastapi":         "flask",           # closest vocab proxy
    "tornado":         "flask",
    "aiohttp":         "flask",
    "sqlalchemy":      "flask-sqlalchemy",
    "celery":          "flask",
    "gunicorn":        "gunicorn",
    "uvicorn":         "gunicorn",
    "pytest":          "pytest",
    "alembic":         "alembic",
    # ── Backend / Node ────────────────────────────────────────────
    "sequelize":       "sequelize",
    "typeorm":         "typeorm",
    "prisma":          "typeorm",
    "knex":            "knex",
    "mongoose":        "mongoose",
    # ── Backend / Java ────────────────────────────────────────────
    "spring":          "spring",
    "spring boot":     "spring",
    "hibernate":       "hibernate-orm",
    "junit":           "junit4",
    "maven":           "exec-maven-plugin",
    "gradle":          "exec-maven-plugin",
    # ── Backend / Ruby ────────────────────────────────────────────
    "rails":           "rails_12factor",
    "ruby on rails":   "rails_12factor",
    "rspec":           "rspec",
    "sinatra":         "sinatra",
    # ── Backend / PHP ─────────────────────────────────────────────
    "laravel":         "laravel-mix",
    "symfony":         "laravel-mix",
    # ── Backend / Go ──────────────────────────────────────────────
    "gin":             "express-graphql",
    "echo":            "express-graphql",
    "fiber":           "express-graphql",
    # ── Mobile ────────────────────────────────────────────────────
    "flutter":         "capacitor",
    "dart":            "capacitor",
    "kotlin":          "org.jetbrains.kotlin:kotlin-maven-plugin",
    "jetpack":         "org.jetbrains.kotlin:kotlin-maven-plugin",
    "jetpack compose": "org.jetbrains.kotlin:kotlin-maven-plugin",
    "android sdk":     "org.jetbrains.kotlin:kotlin-maven-plugin",
    "android":         "org.jetbrains.kotlin:kotlin-maven-plugin",
    "swift":           "capacitor",
    "swiftui":         "capacitor",
    "xcode":           "capacitor",
    "cocoapods":       "capacitor",
    "rxjava":          "org.jetbrains.kotlin:kotlin-maven-plugin",
    "rxswift":         "capacitor",
    "coroutines":      "org.jetbrains.kotlin:kotlin-maven-plugin",
    "room":            "org.jetbrains.kotlin:kotlin-maven-plugin",
    "retrofit":        "org.jetbrains.kotlin:kotlin-maven-plugin",
    "ionic":           "ionic-cli",
    "cordova":         "cordova-android",
    "capacitor":       "capacitor",
    # ── DataScientist ─────────────────────────────────────────────
    "tensorflow":      "tensorflow",
    "keras":           "keras",
    "pytorch":         "torch",            # v6 vocab has "torch" (dep.)
    "torch":           "torch",
    "scikit-learn":    "scikit-learn",      # v6 vocab has "scikit-learn" (dep.)
    "sklearn":         "sklearn",           # v6 vocab has "sklearn" (dep.)
    "numpy":           "numpy",            # v6 vocab has "numpy" (dep.)
    "pandas":          "pandas",           # v6 vocab has "pandas" (dep.)
    "matplotlib":      "matplotlib",
    "seaborn":         "seaborn",
    "plotly":          "matplotlib",        # no plotly in vocab, matplotlib is proxy
    "scipy":           "scipy",            # v6 vocab has "scipy" (dep.)
    "jupyter":         "jupyter",
    "jupyter notebook":"notebook",
    "hugging face":    "transformers",      # v6 vocab has "transformers" (dep.)
    "huggingface":     "transformers",
    "transformers":    "transformers",
    "xgboost":         "xgboost",          # v6 vocab has "xgboost" (dep.)
    "lightgbm":        "lightgbm",         # v6 vocab has "lightgbm" (dep.)
    "langchain":       "langchain",        # v6 vocab has "langchain" (dep.)
    "openai":          "openai",           # v6 vocab has "openai" (dep.)
    "nltk":            "nltk",
    "spacy":           "nltk",
    # ── Database ──────────────────────────────────────────────────
    "postgresql":      "node-postgres",
    "postgres":        "node-postgres",
    "mysql":           "mysql",
    "mongodb":         "mongoose",
    "redis":           "node-redis",
    "elasticsearch":   "mongoose",
    "firebase":        "angularfire",
    # ── Auth / API ────────────────────────────────────────────────
    "jwt":             "passport-jwt",
    "oauth":           "oauthlib",
    "rest api":        "resteasy",
    "rest":            "resteasy",
    "grpc":            "resteasy",
    # ── Testing ───────────────────────────────────────────────────
    "selenium":        "selenium",
    "puppeteer":       "puppeteer",
    "mocha":           "mocha",
    "chai":            "chai-http",
    "jasmine":         "jasmine",
}


def _match(needle: str, haystack: str) -> bool:
    """
    Match a dependency name against a text haystack.
    Compound names (with hyphens, dots, spaces, colons) use substring match —
    punctuation acts as a natural boundary.
    Single-word names require a word boundary to avoid false positives
    (e.g. "chai" inside "chai-http", "spring" inside "offspring").
    """
    if not haystack:
        return False
    if any(c in needle for c in "-.: "):
        return needle in haystack
    return bool(re.search(r'\b' + re.escape(needle) + r'(?:\b|\.)', haystack))


def detect_dependencies(
    text: str,
    vocab_deps: list[str],
    skills_text: str = "",
) -> dict[str, float]:

    text_lower   = text.lower()
    skills_lower = skills_text.lower()
    vocab_lower  = {d.lower(): d for d in vocab_deps}
    found: dict[str, float] = {}

    # Pass 1: direct vocab match
    for dep_lower, dep in vocab_lower.items():
        in_skills = _match(dep_lower, skills_lower)
        in_body   = _match(dep_lower, text_lower)
        if in_skills:
            found[dep] = 0.25
        elif in_body:
            found[dep] = 0.15

    # Pass 2: alias map
    for alias, vocab_dep in _CV_DEP_ALIASES.items():
        if vocab_dep.lower() not in vocab_lower:
            continue
        canonical_dep = vocab_lower[vocab_dep.lower()]

        in_skills = _match(alias, skills_lower)
        in_body   = _match(alias, text_lower)

        # Also check .js-stripped variant (e.g. "react.js" → try "react" too)
        if not in_skills and not in_body:
            base = alias.removesuffix(".js")
            if base == alias:
                base = alias.removesuffix("js")
            if base != alias:
                in_skills = _match(base, skills_lower)
                in_body   = _match(base, text_lower)

        if in_skills:
            found[canonical_dep] = max(found.get(canonical_dep, 0), 0.25)
        elif in_body:
            found[canonical_dep] = max(found.get(canonical_dep, 0), 0.15)

    return found