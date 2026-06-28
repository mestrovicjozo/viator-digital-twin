"""Konfiguracija puteva, sjemena, hiperparametara."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DZS_DIR = DATA_DIR / "dzs"
CONTRACTS_FILE = ROOT / "UGOVORI VD.xlsx"

# Reproducibilnost
DEFAULT_SEED = 42

# Vremenski okviri
HISTORY_START = "2019-01"
DEFAULT_CUTOFF = "2024-12"          # podaci do tu se koriste za trening (backtest)
DEFAULT_HORIZON_MONTHS = 12         # koliko mjeseci naprijed simulira

# Arhetipovi
N_ARCHETYPES = 5
ARCHETYPE_FEATURES = [
    "total_contracts", "avg_duration_months", "duration_std",
    "mean_renewal_gap_days", "pct_premium", "pct_standard", "pct_commercial",
    "upgrade_rate", "downgrade_rate", "model_swap_rate",
    "tenure_months", "active_contracts", "avg_monthly_km",
    "contracts_per_year",
]

# Simulator
DEFAULT_N_RUNS = 1000
MAX_ACTIVE_CONTRACTS_PER_AGENT = 60   # tvrdi cap (CLIENT-086 ima 91 — ostavi malo zracne pute)
CHURN_THRESHOLD_MONTHS = 18           # >18 mj bez aktivnosti -> churn flag

# Makro indikatori — sufiksi koji ce biti u CSV-ovima
MACRO_INDICATORS = [
    "cci",          # consumer confidence
    "retail",       # retail trade index
    "industry",     # industrial production
    "unemp",        # stopa nezaposlenosti
    "cpi",          # potrosacke cijene (yoy)
    "tourism",      # turisticka nocenja
    "new_reg",      # nove registracije osobnih vozila
]
