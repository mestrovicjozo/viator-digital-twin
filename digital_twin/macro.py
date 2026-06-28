"""Faza 0 — DZS makro data layer.

Strategija:
1. Ako u `data/dzs/` postoje CSV-ovi nazvani po indikatoru (npr. `cci.csv`
   s kolonama `month,value`), automatski se ucitavaju.
2. Inace generira **sintezirane ali realisticne** mjesecne serije
   2019-01 → 2026-12 kalibrirane na poznate hrvatske ekonomske oblike
   (COVID 2020 dip, inflacijski val 2022, oporavak turizma…).

Output: jedinstveni DataFrame indeksiran po Period('M') s kolonama
po MACRO_INDICATORS.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd

from .config import DZS_DIR, MACRO_INDICATORS, HISTORY_START


def _month_range(start: str = HISTORY_START, end: str = "2026-12") -> pd.PeriodIndex:
    return pd.period_range(start=start, end=end, freq="M")


def _seasonal(months: pd.PeriodIndex, amp: float, peak_month: int = 7) -> np.ndarray:
    """Sinusoida amplitude `amp` s vrhom u `peak_month`."""
    m = months.month.values
    return amp * np.sin(2 * np.pi * (m - (peak_month - 3)) / 12)


def _gauss_bump(months: pd.PeriodIndex, center: str, sd_months: float, amp: float) -> np.ndarray:
    """Gauss spike/drop centriran u `center` (npr. '2020-04')."""
    c = pd.Period(center, freq="M")
    diffs = np.array([(p - c).n for p in months], dtype=float)
    return amp * np.exp(-(diffs ** 2) / (2 * sd_months ** 2))


def _synthetic_series(name: str, months: pd.PeriodIndex, rng: np.random.Generator) -> pd.Series:
    """Kalibrirani sinteticki niz po HR ekonomskoj povijesti.

    NAPOMENA: oblici i razine *priblizno* prate javno poznate trendove
    DZS/Eurostat; nisu egzaktne brojke. Zamijeni stvarnim CSV-om kad bude
    dostupan.
    """
    n = len(months)
    base = np.zeros(n)
    noise_sd = 0.0

    if name == "cci":  # consumer confidence, oko -10..10
        base = -5.0 * np.ones(n)
        base += 2 * np.linspace(0, 1, n)                # blagi rastuci trend
        base += _gauss_bump(months, "2020-05", 3, -20)  # COVID krah
        base += _gauss_bump(months, "2022-10", 5, -12)  # inflacijski val
        base += _gauss_bump(months, "2024-06", 6, 5)    # oporavak
        noise_sd = 1.8

    elif name == "retail":  # retail trade index, baza ~100
        base = 100 + np.linspace(0, 18, n)              # rast 2019-2026
        base += _seasonal(months, amp=4, peak_month=12)  # prosinacki vrh
        base += _gauss_bump(months, "2020-04", 1.5, -22)  # lockdown
        base += _gauss_bump(months, "2022-11", 4, -5)    # inflacija
        noise_sd = 1.5

    elif name == "industry":  # industrijska proizvodnja, baza ~100
        base = 100 + np.linspace(0, 12, n)
        base += _seasonal(months, amp=3, peak_month=10)
        base += _gauss_bump(months, "2020-04", 2, -18)
        base += _gauss_bump(months, "2022-09", 3, -4)
        noise_sd = 1.8

    elif name == "unemp":  # stopa nezaposlenosti %
        base = 7.0 - np.linspace(0, 2.5, n)             # pad s 7% na ~4.5%
        base += _gauss_bump(months, "2020-08", 4, 3.2)  # COVID skok
        base += _seasonal(months, amp=0.8, peak_month=2)  # zima visa
        noise_sd = 0.2

    elif name == "cpi":  # godisnja inflacija %
        base = 1.5 + np.zeros(n)
        # 2021-2022 val
        base += _gauss_bump(months, "2022-10", 5, 11)    # vrh ~13%
        base += _gauss_bump(months, "2023-08", 6, 3)
        base += _gauss_bump(months, "2024-06", 8, 0.5)
        noise_sd = 0.25

    elif name == "tourism":  # noćenja, milijuni
        base = 4.0 + np.linspace(0, 1.5, n)             # baseline ~4M, raste
        base += 14 * np.exp(-((months.month.values - 7.5) ** 2) / 4)  # ljetni vrh
        base += _gauss_bump(months, "2020-07", 1.5, -10)  # COVID kolaps sezone
        base += _gauss_bump(months, "2021-07", 2.5, -4)
        noise_sd = 0.4

    elif name == "new_reg":  # nove registracije osobnih, tisuće
        base = 4.0 + np.linspace(0, 0.8, n)
        base += _seasonal(months, amp=1.0, peak_month=3)  # proljetni vrh
        base += _gauss_bump(months, "2020-04", 2, -3.5)
        base += _gauss_bump(months, "2022-06", 4, -1.2)
        noise_sd = 0.35

    else:
        base = np.zeros(n)
        noise_sd = 1.0

    noise = rng.normal(0, noise_sd, n)
    values = base + noise
    return pd.Series(values, index=months, name=name)


def _load_csv_if_exists(name: str) -> pd.Series | None:
    path = DZS_DIR / f"{name}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "month" not in df.columns or "value" not in df.columns:
        raise ValueError(f"{path} must have columns: month,value")
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    s = df.set_index("month")["value"].rename(name)
    return s


def load_macro(seed: int = 42) -> pd.DataFrame:
    """Vrati makro tablicu (index = Period('M'), kolone = MACRO_INDICATORS)."""
    months = _month_range()
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(index=months)
    for name in MACRO_INDICATORS:
        real = _load_csv_if_exists(name)
        if real is not None:
            out[name] = real.reindex(months).interpolate(limit_direction="both")
        else:
            out[name] = _synthetic_series(name, months, rng)
    out.index.name = "month"
    return out


def macro_zscore(macro: pd.DataFrame, fit_until: pd.Period | None = None) -> pd.DataFrame:
    """Vrati makro tablicu z-standardiziranu na referentnom razdoblju."""
    ref = macro.loc[:fit_until] if fit_until else macro
    mu = ref.mean()
    sd = ref.std().replace(0, 1.0)
    return (macro - mu) / sd


if __name__ == "__main__":
    m = load_macro()
    print(f"Macro shape: {m.shape}")
    print(f"Range: {m.index.min()} -> {m.index.max()}")
    print()
    print("Last 6 months (raw):")
    print(m.tail(6).round(2).to_string())
    print()
    print("Stats:")
    print(m.describe().round(2).T[["mean", "std", "min", "max"]])
