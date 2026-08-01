

from .models import Developer



DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "health": [
        "health", "medical", "clinic", "hospital", "patient", "doctor",
        "fitness", "wellness", "therapy", "pharma", "ehr", "fhir",
        "telemedicine", "diagnosis", "healthcare", "workout", "nutrition",
        "appointment", "prescription", "symptom",
    ],
    "finance": [
        "finance", "fintech", "bank", "payment", "invoice", "accounting",
        "trading", "stock", "crypto", "wallet", "tax", "budget", "billing",
        "insurance", "loan", "mortgage", "portfolio", "transaction",
        "ledger", "exchange",
    ],
    "sport": [
        "sport", "sports", "football", "basketball", "soccer", "tennis",
        "athlete", "league", "match", "score", "tournament", "coaching",
        "training", "gym", "performance", "fitness", "race", "cycling",
        "swimming", "cricket",
    ],
    "education": [
        "education", "learning", "course", "student", "school", "university",
        "quiz", "exam", "tutor", "elearning", "lms", "curriculum",
        "classroom", "teacher", "lesson", "assignment", "grade", "lecture",
        "mooc", "bootcamp",
    ],
    "ecommerce": [
        "ecommerce", "shop", "store", "cart", "checkout", "product",
        "inventory", "order", "marketplace", "retail", "catalogue",
        "shipping", "vendor", "purchase", "wishlist", "storefront",
        "listing", "buyer", "seller",
    ],
    "social": [
        "social", "chat", "messaging", "community", "feed", "post",
        "follow", "friend", "profile", "notification", "forum", "comment",
        "like", "share", "thread", "mention", "dm", "inbox",
    ],
    "devtools": [
        "devtools", "sdk", "framework", "library", "compiler", "linter",
        "debugger", "cli", "plugin", "extension", "toolchain", "scaffold",
        "boilerplate", "generator", "template", "repl", "formatter",
        "bundler", "transpiler",
    ],
    "data": [
        "analytics", "dashboard", "reporting", "visualization", "bi",
        "warehouse", "etl", "pipeline", "metrics", "telemetry", "insight",
        "chart", "graph", "dataset", "aggregation", "query", "olap",
        "clickhouse", "bigquery",
    ],
    "gaming": [
        "game", "gaming", "unity", "unreal", "player", "level", "engine",
        "multiplayer", "leaderboard", "sprite", "physics", "quest",
        "dungeon", "rpg", "shooter", "puzzle", "simulation", "godot",
    ],
    "iot": [
        "iot", "embedded", "sensor", "arduino", "raspberry", "firmware",
        "hardware", "mqtt", "device", "automation", "microcontroller",
        "gpio", "actuator", "telemetry", "protocol", "wearable", "edge",
    ],
    "security": [
        "security", "cybersecurity", "pentest", "vulnerability", "exploit",
        "firewall", "encryption", "authentication", "oauth", "jwt",
        "threat", "malware", "audit", "compliance", "siem", "ctf",
        "intrusion", "forensics",
    ],
    "media": [
        "media", "video", "audio", "streaming", "podcast", "music",
        "image", "photo", "gallery", "player", "codec", "transcoding",
        "subtitle", "playlist", "broadcast", "vod", "livestream",
    ],
    "travel": [
        "travel", "booking", "flight", "hotel", "accommodation", "trip",
        "itinerary", "reservation", "tourism", "destination", "map",
        "navigation", "geolocation", "route", "transport",
    ],
    "realestate": [
        "realestate", "property", "rent", "mortgage", "listing", "landlord",
        "tenant", "apartment", "house", "agent", "valuation", "lease",
        "construction", "architecture",
    ],
}

# Canonical domain names for validation (lowercase)
KNOWN_DOMAINS: set[str] = set(DOMAIN_KEYWORDS.keys())


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

def compute_domain_affinity(dev: Developer, project_domain: str) -> float | None:

    if not project_domain:
        return 1.0                                    # ← was None in your edit, must be 1.0

    domain_lower = project_domain.strip().lower()

    if domain_lower not in KNOWN_DOMAINS:
        return 1.0                                    # unknown domain — neutral

    domain_scores: dict[str, float] = dev.features.get("domain_scores", {})
    if not domain_scores:
        return None                                   # ← this is the only one that should be None

    FLOOR, CEIL = 0.65, 1.20
    raw_score   = float(domain_scores.get(domain_lower, 0.0))
    return round(FLOOR + (CEIL - FLOOR) * raw_score, 4)


def apply_domain_affinity(base_prob: float, affinity: float) -> float:

    if affinity is None:
        return base_prob
    return round(min(base_prob * affinity, 1.0), 6)