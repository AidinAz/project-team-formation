

import os

# Load variables from a local .env file if python-dotenv is installed (never commit .env).
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
except ImportError:
    pass

# ── GitHub ────────────────────────────────────────────────────────────────────

GITHUB_TOKEN  = os.environ.get("GITHUB_TOKEN",  "")
GITHUB_TOKEN2 = os.environ.get("GITHUB_TOKEN2", "")   # ← fill in your second token here

# All active tokens — github_client rotates through these automatically
GITHUB_TOKENS = [t for t in [GITHUB_TOKEN, GITHUB_TOKEN2] if t]

COMMITS_PER_REPO = 10   # max commits sampled per repo
MAX_REPOS        = 20   # cap to avoid very long runs

# ── Model / vocab files ───────────────────────────────────────────────────────

VOCAB_PATH = "model_vocab.json"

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