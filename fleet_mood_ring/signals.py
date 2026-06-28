"""Faza 1 — Signal engineering.

Po mjesecu (i opcijski po segmentu) racuna sirove ponasajne signale.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .config import ROLLING_WINDOW_MONTHS, MIN_CONTRACTS_PER_BUCKET, EARLIEST_INDEX_MONTH


SIGNAL_DEFS = {
    "n_contracts": "Broj novih ugovora (volumen)",
    "model_swap_rate": "% ugovora gdje je vozilo zamijenjeno",
    "activation_delay_avg": "Prosjecni dani kasnjenja aktivacije",
    "avg_duration_months": "Prosjecno trajanje novog ugovora",
    "renewal_share": "% novih ugovora koji su renewali",
    "renewal_velocity_days": "Prosjecni dani od prosle do nove aktivacije (renewali)",
    "premium_share": "% novih ugovora u premium segmentu",
    "commercial_share": "% novih ugovora u commercial segmentu",
    "upgrade_rate": "% renewala s tier upgradeom",
    "downgrade_rate": "% renewala s tier downgradeom",
    "km_request_avg": "Prosjecna ugovorena mjesecna kilometraza",
}


def _bucket_metrics(group: pd.DataFrame) -> pd.Series:
    """Izracunaj sve sirove signale za jedan vremenski bucket."""
    n = len(group)
    renewals = group[group["is_renewal"]]
    return pd.Series({
        "n_contracts": n,
        "model_swap_rate": group["model_swap"].mean(),
        "activation_delay_avg": group["activation_delay_days"].mean(),
        "avg_duration_months": group["duration_months"].mean(),
        "renewal_share": group["is_renewal"].mean(),
        "renewal_velocity_days": renewals["renewal_gap_days"].mean() if len(renewals) else np.nan,
        "premium_share": (group["segment"] == "premium").mean(),
        "commercial_share": (group["segment"] == "commercial").mean(),
        "upgrade_rate": renewals["is_upgrade"].mean() if len(renewals) else np.nan,
        "downgrade_rate": renewals["is_downgrade"].mean() if len(renewals) else np.nan,
        "km_request_avg": group["monthly_km"].mean(),
    })


def compute_monthly_signals(df: pd.DataFrame, segment: str | None = None) -> pd.DataFrame:
    """Vraca DataFrame indeksiran po mjesecu (period) s svim sirovim signalima.

    Ako je `segment` proslijedjen, filtrira samo taj segment (za drill-down).
    Primjenjuje rolling smoothing (Faza 1) i odbacuje mjesece s premalo podataka.
    """
    work = df.copy()
    if segment:
        work = work[work["segment"] == segment]

    grouped = work.groupby("activation_month").apply(_bucket_metrics, include_groups=False)

    # rasponsko poravnanje na sve mjesece (i ako negdje 0 ugovora -> NaN)
    if len(grouped) == 0:
        return grouped
    full_range = pd.period_range(grouped.index.min(), grouped.index.max(), freq="M")
    grouped = grouped.reindex(full_range)
    grouped.index.name = "month"

    # rolling smoothing za stabilnost s tankim mjesecima
    smoothed = grouped.rolling(window=ROLLING_WINDOW_MONTHS, min_periods=1).mean()
    # zadrzi n_contracts kao zbroj umjesto prosjeka rolling prozora
    smoothed["n_contracts"] = grouped["n_contracts"].rolling(
        window=ROLLING_WINDOW_MONTHS, min_periods=1
    ).sum()

    # filter rane periode s premalo podataka
    earliest = pd.Period(EARLIEST_INDEX_MONTH, freq="M")
    smoothed = smoothed[smoothed.index >= earliest]

    # gdje je n_contracts < MIN_CONTRACTS_PER_BUCKET -> sve signale stavi na NaN (osim broja)
    mask_thin = smoothed["n_contracts"] < MIN_CONTRACTS_PER_BUCKET
    for col in smoothed.columns:
        if col == "n_contracts":
            continue
        smoothed.loc[mask_thin, col] = np.nan

    return smoothed


def compute_segment_breakdown(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Vrati dict {segment: signals_df} za drill-down."""
    out = {"all": compute_monthly_signals(df, segment=None)}
    for seg in ["standard", "premium", "commercial"]:
        out[seg] = compute_monthly_signals(df, segment=seg)
    return out


if __name__ == "__main__":
    from .data_prep import prepare

    df = prepare()
    sig = compute_monthly_signals(df)
    print(f"Signals shape: {sig.shape}")
    print(f"Period range: {sig.index.min()} -> {sig.index.max()}")
    print()
    print("Last 6 months:")
    print(sig.tail(6).round(2).to_string())
    print()
    print("Signal coverage (non-null %):")
    print((sig.notna().mean() * 100).round(1).to_string())
