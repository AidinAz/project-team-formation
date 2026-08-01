

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SAIA_API_KEY, SAIA_API_URL, DEFAULT_MODEL

try:
    from openai import OpenAI
except ImportError:
    sys.exit(
        "\n[ERROR] The 'openai' package is required.\n"
        "  Install it with:  pip install openai\n"
    )


# ── Client ────────────────────────────────────────────────────────────────────

def _get_client() -> "OpenAI":
    """Return a configured OpenAI client pointed at the SAIA endpoint."""
    return OpenAI(
        api_key=SAIA_API_KEY,
        base_url=SAIA_API_URL,
    )


# ── API compatibility shims ───────────────────────────────────────────────────
# These match the signatures expected by project_to_team/main.py so no other
# files need to change.

def check_ollama() -> tuple[bool, list[str]]:

    try:
        client = _get_client()
        models = client.models.list()
        model_names = [m.id for m in models.data]
        return True, model_names
    except Exception as e:
        print(f"  [WARN] Could not reach SAIA API: {e}")
        return False, []


def generate(prompt: str, model: str = DEFAULT_MODEL, temperature: float = 0.2) -> str:

    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior engineering team architect. "
                        "You respond only with valid JSON, no markdown, no explanation."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=temperature,
            max_tokens=500,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        sys.exit(f"\n[ERROR] SAIA API request failed: {e}\n")


def resolve_model(requested: str, available: list[str]) -> str:

    if requested in available:
        return requested

    # Substring match — e.g. "llama3.1" matches "meta-llama-3.1-8b-instruct"
    closest = next(
        (m for m in available if requested.lower().replace(".", "").replace("-", "")
         in m.lower().replace(".", "").replace("-", "")),
        None,
    )
    if closest:
        print(f"  Using: {closest}")
        return closest

    if available:
        print(f"\n  [WARN] Model '{requested}' not found.")
        print(f"  Available: {available}")
        fallback = available[0]
        print(f"  Falling back to: {fallback}\n")
        return fallback

    sys.exit(
        f"\n  [ERROR] No models available from SAIA API.\n"
        f"  Check your API key in config.py.\n"
    )