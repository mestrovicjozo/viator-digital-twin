"""Faza 0 — Priprema podataka.

Ucitava UGOVORI VD.xlsx, ciscenje, izvedeni stupci, segment mapping.
Output: pandas DataFrame s dodatnim feature stupcima.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .config import DATA_FILE, DURATION_TIERS
from .segments import classify_segment, model_price_tier


COLUMNS_RENAME = {
    "Broj": "contract_id",
    "Status": "status",
    "Klijent": "client",
    "Predviđeni početak": "planned_start",
    "Predviđeni kraj": "planned_end",
    "Aktivacija": "activation",
    "Kraj prema aktivaciji": "end_by_activation",
    "Trajanje (mjeseci)": "duration_months",
    "Trajanje (dani)": "duration_days",
    "Stvarni povrat": "actual_return",
    "Trajanje (mjeseci prema povratu)": "actual_duration_months",
    "Trajanje (dani prema povratu)": "actual_duration_days",
    "Model vozila prema ugovoru": "contracted_model",
    "Trenutno vozilo - model": "current_model",
    "Trenutno vozilo": "license_plate",
    "Mjesečna kilometraža": "monthly_km",
}


def _duration_tier(months: float | None) -> str:
    if pd.isna(months):
        return "unknown"
    for name, (lo, hi) in DURATION_TIERS.items():
        if lo <= months <= hi:
            return name
    return "unknown"


def load_contracts(path=DATA_FILE) -> pd.DataFrame:
    """Ucitaj sirove ugovore i preimenuj kolone."""
    df = pd.read_excel(path)
    df = df.rename(columns=COLUMNS_RENAME)
    return df


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaj izvedene stupce relevantne za signal engineering."""
    df = df.copy()

    # vremenski bucketi po aktivaciji
    df["activation_month"] = df["activation"].dt.to_period("M")
    df["activation_quarter"] = df["activation"].dt.to_period("Q")
    df["activation_year"] = df["activation"].dt.year

    # delta izmedju planiranog i stvarnog pocetka
    df["activation_delay_days"] = (df["activation"] - df["planned_start"]).dt.days

    # model swap — klijent u trenutku snimanja vozi drugi model nego sto je ugovoreno
    both_known = df["contracted_model"].notna() & df["current_model"].notna()
    df["model_swap"] = both_known & (df["contracted_model"] != df["current_model"])

    # segmentacija + tier
    df["segment"] = df["current_model"].apply(classify_segment)
    df["price_tier"] = df["current_model"].apply(model_price_tier)
    df["duration_tier"] = df["duration_months"].apply(_duration_tier)

    # is_renewal: ima li isti klijent prethodni ugovor (po datumu aktivacije)?
    df = df.sort_values(["client", "activation"]).reset_index(drop=True)
    df["prev_activation"] = df.groupby("client")["activation"].shift(1)
    df["prev_end"] = df.groupby("client")["end_by_activation"].shift(1)
    df["prev_price_tier"] = df.groupby("client")["price_tier"].shift(1)
    df["is_renewal"] = df["prev_activation"].notna()
    df["renewal_gap_days"] = (df["activation"] - df["prev_end"]).dt.days
    # ako je sklopio novi ugovor *prije* nego sto je stari istekao -> negativan gap (preklapanje)

    # upgrade / downgrade vs prethodni ugovor istog klijenta
    df["tier_change"] = df["price_tier"] - df["prev_price_tier"]
    df["is_upgrade"] = df["tier_change"] > 0
    df["is_downgrade"] = df["tier_change"] < 0

    return df


def prepare() -> pd.DataFrame:
    """End-to-end: load + enrich."""
    raw = load_contracts()
    return enrich(raw)


if __name__ == "__main__":
    df = prepare()
    print(f"Loaded {len(df)} contracts")
    print(f"Date range: {df['activation'].min()} -> {df['activation'].max()}")
    print(f"Unique clients: {df['client'].nunique()}")
    print(f"Multi-contract clients: {(df['client'].value_counts() > 1).sum()}")
    print()
    print("Segment distribution:")
    print(df["segment"].value_counts())
    print()
    print("Price tier distribution:")
    print(df["price_tier"].value_counts().sort_index())
    print()
    print(f"Model swap rate: {100*df['model_swap'].mean():.1f}%")
    print(f"Renewal rate: {100*df['is_renewal'].mean():.1f}%")
    print(f"Upgrade rate (of renewals): {100*df.loc[df['is_renewal'], 'is_upgrade'].mean():.1f}%")
    print(f"Downgrade rate (of renewals): {100*df.loc[df['is_renewal'], 'is_downgrade'].mean():.1f}%")
