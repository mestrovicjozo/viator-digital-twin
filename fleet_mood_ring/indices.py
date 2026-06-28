"""Faza 2 — Kompozitni indeksi: CMI / EAI / DHI.

Svaki indeks je linearna kombinacija z-skorova sirovih signala,
mapirana na skalu 0-100 (percentil unutar vlastite povijesti).
"""
from __future__ import annotations
import pandas as pd
import numpy as np


# Definicije indeksa: signal -> tezina (predznak vec ugraden).
# Pozitivna tezina = veca vrijednost signala povecava indeks.

INDEX_DEFS = {
    "CMI": {  # Customer Mood Index — vise = sretniji
        "model_swap_rate": -1.0,
        "renewal_share": +1.0,
        "renewal_velocity_days": -1.0,  # niza (negativnija) = bolje
        "avg_duration_months": +1.0,
        "upgrade_rate": +0.5,
        "downgrade_rate": -1.0,
    },
    "EAI": {  # Economic Anxiety Index — vise = oprezniji
        "premium_share": -1.0,
        "commercial_share": +0.5,
        "downgrade_rate": +1.0,
        "avg_duration_months": -1.0,
        "km_request_avg": -1.0,
        "activation_delay_avg": +0.5,
    },
    "DHI": {  # Demand Heat Index — vise = trziste se grije
        "n_contracts": +1.0,
        "upgrade_rate": +1.0,
        "km_request_avg": +0.5,
        "premium_share": +0.5,
    },
}

INDEX_DESCRIPTIONS = {
    "CMI": "Customer Mood Index — koliko su klijenti zadovoljni (vise = sretniji)",
    "EAI": "Economic Anxiety Index — koliko se 'stise kais' (vise = oprezniji)",
    "DHI": "Demand Heat Index — kolika je potrazna toplina (vise = vrelije)",
}


def _zscore(s: pd.Series) -> pd.Series:
    mu = s.mean(skipna=True)
    sd = s.std(skipna=True)
    if sd == 0 or pd.isna(sd):
        return s * 0
    return (s - mu) / sd


def _to_0_100(s: pd.Series) -> pd.Series:
    """Mapiraj z-score seriju u 0-100 putem percentil ranka."""
    return s.rank(pct=True) * 100


def compute_indices(signals: pd.DataFrame) -> pd.DataFrame:
    """Vrati DataFrame indeksiran po mjesecu s kolonama CMI / EAI / DHI + raw z."""
    if signals.empty:
        return pd.DataFrame(columns=list(INDEX_DEFS.keys()))

    # z-score svakog signala
    z = pd.DataFrame(index=signals.index)
    for col in signals.columns:
        z[col] = _zscore(signals[col])

    out = pd.DataFrame(index=signals.index)
    for index_name, weights in INDEX_DEFS.items():
        # ponderirana suma z-skorova
        contrib = pd.DataFrame(index=signals.index)
        total_weight = 0.0
        for sig, w in weights.items():
            if sig in z.columns:
                contrib[sig] = z[sig] * w
                total_weight += abs(w)
        raw = contrib.sum(axis=1, min_count=1) / max(total_weight, 1e-9)
        out[f"{index_name}_raw"] = raw
        out[index_name] = _to_0_100(raw)

    return out


def index_drivers(
    signals: pd.DataFrame, indices: pd.DataFrame, month: pd.Period, index_name: str
) -> pd.DataFrame:
    """Za zadani mjesec i indeks vrati doprinos svakog signala (sorted by abs).

    Pomocni alat za "Sto je pomaknulo indeks?" drill-down.
    """
    weights = INDEX_DEFS[index_name]
    rows = []
    for sig, w in weights.items():
        if sig not in signals.columns:
            continue
        val = signals.loc[month, sig] if month in signals.index else np.nan
        mu = signals[sig].mean(skipna=True)
        sd = signals[sig].std(skipna=True)
        z = (val - mu) / sd if sd and not pd.isna(sd) else 0.0
        contribution = z * w
        rows.append({
            "signal": sig,
            "value": val,
            "mean": mu,
            "z_score": z,
            "weight": w,
            "contribution": contribution,
        })
    out = pd.DataFrame(rows).sort_values("contribution", key=lambda s: s.abs(), ascending=False)
    return out


if __name__ == "__main__":
    from .data_prep import prepare
    from .signals import compute_monthly_signals

    df = prepare()
    sig = compute_monthly_signals(df)
    idx = compute_indices(sig)
    print("Indices shape:", idx.shape)
    print()
    print("Last 6 months (0-100 scale):")
    print(idx[["CMI", "EAI", "DHI"]].tail(6).round(1).to_string())
    print()
    print("Latest drivers — EAI:")
    latest = idx.dropna(subset=["EAI"]).index.max()
    print(f"  Month: {latest}")
    print(index_drivers(sig, idx, latest, "EAI").round(3).to_string(index=False))
