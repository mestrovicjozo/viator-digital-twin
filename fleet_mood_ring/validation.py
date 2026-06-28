"""Faza 3 — Validacija + anomaly detection.

- Sezonska dekompozicija (trend / sezonalno / rezidual) — STL ako moze, inace klasicno
- Anomaly detection: |z(rezidual)| > prag
- Sanity overlay: poznati eventi za prezentaciju
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL, seasonal_decompose

from .config import ANOMALY_Z_THRESHOLD


# Poznati eventi za overlay na grafu. Datum je pocetak mjeseca (Period).
KNOWN_EVENTS = [
    ("2023-07", "Ljetna sezona 2023"),
    ("2023-12", "Kraj fiskalne godine 2023"),
    ("2024-07", "Ljetna sezona 2024"),
    ("2024-12", "Kraj fiskalne godine 2024"),
    ("2025-01", "Pocetak fiskalne godine 2025"),
    ("2025-07", "Ljetna sezona 2025"),
    ("2025-12", "Kraj fiskalne godine 2025"),
    ("2026-01", "Pocetak fiskalne godine 2026"),
]


def decompose_index(series: pd.Series, period: int = 12) -> pd.DataFrame:
    """Vrati DataFrame s trend / seasonal / resid kolonama.

    Koristi STL ako je moguce, fallback na klasicnu dekompoziciju.
    `period` = ocekivana sezonska duljina u mjesecima (12 = godisnji ciklus).
    """
    s = series.dropna().copy()
    s.index = s.index.to_timestamp() if hasattr(s.index, "to_timestamp") else s.index

    if len(s) < 2 * period:
        # premalo za sezonsku dekompoziciju; vrati trend kao rolling mean
        trend = s.rolling(window=min(6, len(s)), min_periods=1).mean()
        return pd.DataFrame({
            "observed": s,
            "trend": trend,
            "seasonal": pd.Series(0.0, index=s.index),
            "resid": s - trend,
        })

    try:
        res = STL(s, period=period, robust=True).fit()
        return pd.DataFrame({
            "observed": s,
            "trend": res.trend,
            "seasonal": res.seasonal,
            "resid": res.resid,
        })
    except Exception:
        res = seasonal_decompose(s, period=period, model="additive", extrapolate_trend="freq")
        return pd.DataFrame({
            "observed": s,
            "trend": res.trend,
            "seasonal": res.seasonal,
            "resid": res.resid,
        })


def detect_anomalies(series: pd.Series, z_threshold: float = ANOMALY_Z_THRESHOLD) -> pd.DataFrame:
    """Identificiraj mjesece gdje rezidual prelazi prag z-skora.

    Vraca DataFrame s kolonama: month, value, resid, z, direction.
    """
    decomp = decompose_index(series, period=12)
    resid = decomp["resid"].dropna()
    if resid.std() == 0 or pd.isna(resid.std()):
        return pd.DataFrame(columns=["month", "value", "resid", "z", "direction"])
    z = (resid - resid.mean()) / resid.std()
    flagged = z[z.abs() > z_threshold]
    if flagged.empty:
        return pd.DataFrame(columns=["month", "value", "resid", "z", "direction"])
    out = pd.DataFrame({
        "month": flagged.index,
        "value": decomp.loc[flagged.index, "observed"].values,
        "resid": flagged.values,
        "z": z.loc[flagged.index].values,
        "direction": np.where(z.loc[flagged.index] > 0, "spike", "drop"),
    }).reset_index(drop=True)
    return out


def known_events_in_range(start: pd.Period, end: pd.Period) -> list[tuple[pd.Period, str]]:
    """Vrati poznate evente unutar [start, end]."""
    out = []
    for d, label in KNOWN_EVENTS:
        p = pd.Period(d, freq="M")
        if start <= p <= end:
            out.append((p, label))
    return out


if __name__ == "__main__":
    from .data_prep import prepare
    from .signals import compute_monthly_signals
    from .indices import compute_indices

    df = prepare()
    sig = compute_monthly_signals(df)
    idx = compute_indices(sig)

    print("Anomalije po indeksu:")
    for name in ["CMI", "EAI", "DHI"]:
        an = detect_anomalies(idx[name])
        print(f"  {name}: {len(an)} anomalija")
        if not an.empty:
            print(an.to_string(index=False))
        print()

    print("STL dekompozicija EAI (zadnji red):")
    d = decompose_index(idx["EAI"])
    print(d.tail(3).round(2).to_string())
