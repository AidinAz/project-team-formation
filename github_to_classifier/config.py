"""
config.py
---------
Central configuration: API credentials, file paths, limits, and the
extension-to-language mapping used across the pipeline.
"""

import os

# Load variables from a local .env file if python-dotenv is installed (never commit .env).
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
except ImportError:
    pass

# ── GitHub ────────────────────────────────────────────────────────────────────

# Dual-token round-robin rotation doubles the effective rate limit.
# Add both tokens here — the client cycles through them per request.
GITHUB_TOKENS = [
    os.environ.get("GITHUB_TOKEN",  ""),
    os.environ.get("GITHUB_TOKEN2", ""),
]
# Filter out empty strings in case one env var isn't set
GITHUB_TOKENS = [t for t in GITHUB_TOKENS if t]

# Keep GITHUB_TOKEN as a single-value alias for any code that still references it
GITHUB_TOKEN = GITHUB_TOKENS[0] if GITHUB_TOKENS else ""

COMMITS_PER_REPO = 100   # max commits sampled per repo
MAX_REPOS        = 100   # total repos fetched before signal-score ranking
TOP_REPOS        = 20    # top repos selected by signal score for deep extraction

# ── Model / vocab files ───────────────────────────────────────────────────────

MODEL_PATH    = "models/technical_roles_model_v6.pkl"
MODEL_FS_PATH = "models/technical_roles_fullstack_model_improved.pkl"
VOCAB_PATH    = "models/model_vocab.json"

# ── Extension → Language (matches training data conventions) ─────────────────

EXT_TO_LANG = {
    ".js": "JavaScript", ".mjs": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".mts": "TypeScript",
    ".vue": "Vue", ".coffee": "CoffeeScript",
    ".py": "Python", ".pyw": "Python", ".ipynb": "Jupyter Notebook",
    ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin",
    ".scala": "Scala", ".groovy": "Groovy", ".clj": "Clojure",
    ".cs": "C#", ".vb": "Visual Basic",
    ".c": "C", ".h": "C", ".cpp": "C++", ".hpp": "C++", ".cc": "C++",
    ".rs": "Rust", ".go": "Go",
    ".rb": "Ruby", ".php": "PHP", ".pl": "Perl", ".lua": "Lua",
    ".ex": "Elixir", ".exs": "Elixir", ".erl": "Erlang",
    ".hs": "Haskell", ".ml": "OCaml", ".jl": "Julia",
    ".r": "R", ".R": "R",
    ".swift": "Swift", ".dart": "Dart",
    ".m": "Objective-C", ".mm": "Objective-C++",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell",
    ".ps1": "PowerShell",
    ".html": "HTML", ".htm": "HTML",
    ".css": "CSS", ".scss": "CSS", ".sass": "CSS", ".less": "CSS",
    ".xml": "XML", ".wasm": "WebAssembly",
    ".sql": "SQL", ".graphql": "GraphQL",
    ".tf": "HCL", ".hcl": "HCL",
    ".md": "Markdown",
    ".dockerfile": "Dockerfile",
    ".vim": "Vim script",
    ".el": "Emacs Lisp",
    ".cmake": "CMake",
    ".make": "Makefile", ".mk": "Makefile",
    ".sol": "Solidity",
}


# ── SAIA Chat AI API (OpenAI-compatible) ─────────────────────────────────────
# Endpoint and key for the GWDG Academic Cloud LLM service.
# Key is valid for 6 months — regenerate at https://saia.gwdg.de/dashboard

SAIA_API_KEY = os.environ.get("SAIA_API_KEY", "")
SAIA_API_URL = "https://chat-ai.academiccloud.de/v1"

# ── Ollama (local, legacy) ────────────────────────────────────────────────────
# Kept for backwards compatibility if running locally without the SAIA API.
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_MODEL = "meta-llama-3.1-8b-instruct"

# ── Team formation ────────────────────────────────────────────────────────────
ROLE_DESCRIPTIONS = {
    "Backend":       "Server-side logic, APIs, databases, authentication",
    "Frontend":      "Web UI, React/Vue/Angular, CSS, user experience",
    "Mobile":        "iOS/Android/Flutter apps, React Native, Swift, Kotlin",
    "DevOps":        "CI/CD, Docker, Kubernetes, cloud infrastructure, deployment",
    "DataScientist": "Data analysis, statistics, ML, deep learning, LLMs, model training/inference",
}

ROLE_ICONS = {
    "Backend":       "⚙️ ",
    "Frontend":      "🖥️ ",
    "Mobile":        "📱",
    "DevOps":        "🚀",
    "DataScientist": "📊",
}
