"""Mapping modela vozila u segmente.

3 segmenta: premium, commercial, standard.
Klasifikacija po marki + keyword heuristici na imenu modela.
"""
from __future__ import annotations
import re

PREMIUM_BRANDS = {
    "audi", "bmw", "mercedes", "porsche", "lexus", "volvo",
    "land rover", "jaguar", "tesla", "maserati", "bentley",
    "alfa romeo", "mini",
}

COMMERCIAL_KEYWORDS = {
    "combo", "partner", "berlingo", "doblo", "ducato", "boxer",
    "transporter", "caddy", "trafic", "master", "sprinter",
    "crafter", "movano", "vivaro", "cabin crew", "fg ",
    "3 sjedala", "2 sjedala", " m3", "kombi", "expert",
    "jumper", "jumpy", "scudo", "talento", "nv ",
}


def classify_segment(model_full: str | None) -> str:
    """Vraca segment: 'premium', 'commercial' ili 'standard'."""
    if not model_full or not isinstance(model_full, str):
        return "unknown"
    s = model_full.lower().strip()

    for kw in COMMERCIAL_KEYWORDS:
        if kw in s:
            return "commercial"

    first_word = s.split()[0] if s else ""
    if first_word in PREMIUM_BRANDS:
        return "premium"
    # "land rover" i "alfa romeo" su 2 rijeci
    two = " ".join(s.split()[:2])
    if two in PREMIUM_BRANDS:
        return "premium"

    return "standard"


# Aproksimacija "klase cijene" za upgrade/downgrade detekciju u istom klijentu.
# Vise = skuplji segment.
SEGMENT_TIER = {
    "commercial": 1,
    "standard": 2,
    "premium": 3,
    "unknown": 2,
}


def model_price_tier(model_full: str | None) -> int:
    """Vraca cjenovni tier 1-3 na temelju segmenta i kljucnih rijeci."""
    seg = classify_segment(model_full)
    base = SEGMENT_TIER[seg]
    if not model_full or not isinstance(model_full, str):
        return base
    s = model_full.lower()
    # bonus za "veliki" model unutar marke
    if re.search(r"\b(q5|q7|q8|x[5-7]|gls|gle|g class|cayenne|panamera|kodiaq|superb|tarraco)\b", s):
        return min(base + 1, 3)
    return base
