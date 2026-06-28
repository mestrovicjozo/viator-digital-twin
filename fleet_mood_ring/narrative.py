"""Faza 5 — Narrative generator (rule-based, bez LLM API ovisnosti).

Za zadani mjesec i indeks generira kratku tekstualnu interpretaciju
na temelju najjacih signal drivera i smjera promjene.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .indices import index_drivers, INDEX_DEFS


SIGNAL_LABELS = {
    "n_contracts": ("broj novih ugovora", "ugovora mjesecno"),
    "model_swap_rate": ("ucestalost zamjene vozila usred ugovora", "%"),
    "activation_delay_avg": ("kasnjenje aktivacije ugovora", "dana"),
    "avg_duration_months": ("prosjecno trajanje novog ugovora", "mjeseci"),
    "renewal_share": ("udio renewala medju novim ugovorima", "%"),
    "renewal_velocity_days": ("vrijeme do obnove (negativno = unaprijed)", "dana"),
    "premium_share": ("udio premium ugovora", "%"),
    "commercial_share": ("udio commercial / utility ugovora", "%"),
    "upgrade_rate": ("stopa upgradea kod renewala", "%"),
    "downgrade_rate": ("stopa downgradea kod renewala", "%"),
    "km_request_avg": ("prosjecna ugovorena kilometraza", "km/mj"),
}

INDEX_LABELS = {
    "CMI": "raspolozenja klijenata",
    "EAI": "ekonomske anksioznosti",
    "DHI": "potrazne topline",
}


def _format_value(signal: str, value: float) -> str:
    _, unit = SIGNAL_LABELS.get(signal, (signal, ""))
    if pd.isna(value):
        return "n/a"
    if unit == "%":
        return f"{value*100:.1f}%"
    if unit == "dana":
        return f"{value:.1f} dana"
    if unit == "mjeseci":
        return f"{value:.1f} mj"
    if unit == "km/mj":
        return f"{int(round(value))} km/mj"
    if unit == "ugovora mjesecno":
        return f"{int(round(value))}"
    return f"{value:.2f}"


def explain_month(
    signals: pd.DataFrame,
    indices: pd.DataFrame,
    month: pd.Period,
    index_name: str,
    top_n: int = 3,
) -> str:
    """Generira tekstualno objasnjenje vrijednosti indeksa za zadani mjesec."""
    if month not in indices.index:
        return f"Nema podataka za {month}."

    value = indices.loc[month, index_name]
    if pd.isna(value):
        return f"Indeks {index_name} za {month} nije izracunljiv (premalo podataka)."

    # smjer u odnosu na prosjek
    mean_val = indices[index_name].mean(skipna=True)
    above_below = "iznad" if value > mean_val else "ispod"
    delta = abs(value - mean_val)

    drivers = index_drivers(signals, indices, month, index_name)
    drivers = drivers.dropna(subset=["contribution"])
    drivers = drivers.iloc[:top_n]

    intro = (
        f"**{month}** — Indeks **{index_name}** = **{value:.0f}/100** "
        f"({INDEX_LABELS.get(index_name, index_name)}), "
        f"{delta:.0f} bodova {above_below} prosjeka."
    )

    if drivers.empty:
        return intro

    bullets = []
    for _, row in drivers.iterrows():
        sig = row["signal"]
        label, _ = SIGNAL_LABELS.get(sig, (sig, ""))
        val_str = _format_value(sig, row["value"])
        z = row["z_score"]
        contrib = row["contribution"]
        direction = "↑" if z > 0 else "↓"
        magnitude = (
            "ekstreman" if abs(z) > 2.5 else
            "izrazit" if abs(z) > 1.5 else
            "umjeren" if abs(z) > 0.7 else
            "blag"
        )
        push = "podize" if contrib > 0 else "snizava"
        bullets.append(
            f"- {direction} **{label}** = {val_str} "
            f"({magnitude} odmak, z={z:+.2f}) — {push} indeks"
        )

    return intro + "\n\n**Glavni driveri:**\n" + "\n".join(bullets)


def headline(indices: pd.DataFrame, month: pd.Period) -> str:
    """Jedna recenica koja opisuje cjelokupno stanje za mjesec."""
    if month not in indices.index:
        return "Nema podataka."
    cmi = indices.loc[month, "CMI"]
    eai = indices.loc[month, "EAI"]
    dhi = indices.loc[month, "DHI"]

    parts = []
    if cmi >= 70:
        parts.append("klijenti **iznadprosjecno zadovoljni**")
    elif cmi <= 30:
        parts.append("klijenti pokazuju **znakove nezadovoljstva**")
    else:
        parts.append("raspolozenje klijenata u prosjeku")

    if eai >= 70:
        parts.append("vidljiv je **pojacan ekonomski oprez**")
    elif eai <= 30:
        parts.append("ekonomska atmosfera **opustena**")

    if dhi >= 70:
        parts.append("potraznja **vrlo jaka**")
    elif dhi <= 30:
        parts.append("potraznja **prigusena**")

    return f"**{month}:** " + "; ".join(parts) + "."


if __name__ == "__main__":
    from .data_prep import prepare
    from .signals import compute_monthly_signals
    from .indices import compute_indices

    df = prepare()
    sig = compute_monthly_signals(df)
    idx = compute_indices(sig)

    latest = idx.dropna(subset=["CMI"]).index.max()
    print(headline(idx, latest))
    print()
    for name in ["CMI", "EAI", "DHI"]:
        print(explain_month(sig, idx, latest, name))
        print()
