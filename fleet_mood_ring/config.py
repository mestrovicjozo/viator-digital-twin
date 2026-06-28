"""Konfiguracija putanja i konstanti."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "UGOVORI VD.xlsx"
SERVICES_FILE = ROOT / "Servisi za analizu.xlsx"

# Vremenski parametri
MIN_CONTRACTS_PER_BUCKET = 8           # minimalan broj ugovora za stabilan signal
ROLLING_WINDOW_MONTHS = 3              # rolling smoothing za sirove signale
ANOMALY_Z_THRESHOLD = 1.5              # |z| > 1.5 = anomalija
EARLIEST_INDEX_MONTH = "2023-01"       # ignoriraj rane mjesece (premalo podataka)

# Standardne duljine ugovora (mjeseci) → tier mapping
DURATION_TIERS = {
    "short": (0, 12),      # 1-12 mj
    "medium": (13, 24),    # 13-24 mj
    "long": (25, 36),      # 25-36 mj
    "very_long": (37, 999),
}
