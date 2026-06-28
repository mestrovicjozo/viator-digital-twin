"""Faza 1 (priprema) — ucitavanje ugovora i izvedeni feature stupci.

Reusea logiku iz `fleet_mood_ring.data_prep` (vec testirana), uz dodatak
"event log" reprezentacije pogodne za simulator.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from fleet_mood_ring.data_prep import prepare as _prepare_base

from .config import CONTRACTS_FILE


def load_enriched_contracts() -> pd.DataFrame:
    """Vrati obogacenu kopiju UGOVORI VD s flagovima i lag varijablama."""
    df = _prepare_base()
    # konzistentnost: drop unknown segmenti (rijetko ali za clean state)
    if "segment" in df.columns:
        df = df[df["segment"] != "unknown"].copy()
    return df


def build_monthly_events(df: pd.DataFrame) -> pd.DataFrame:
    """Pretvori sirovi df u monthly panel: jedan red = (client, month, akcija/i)."""
    events = df.copy()
    events["month"] = events["activation"].dt.to_period("M")
    # primarna akcija je new_contract; renewal i swap su markirani
    events["action_new_contract"] = 1
    events["action_renewal"] = events["is_renewal"].astype(int)
    events["action_swap"] = events["model_swap"].astype(int)
    cols = [
        "client", "month", "contract_id", "segment", "price_tier",
        "duration_months", "monthly_km", "activation",
        "end_by_activation", "activation_delay_days",
        "is_renewal", "is_upgrade", "is_downgrade", "model_swap",
    ]
    return events[cols].reset_index(drop=True)


if __name__ == "__main__":
    df = load_enriched_contracts()
    ev = build_monthly_events(df)
    print(f"Ugovora: {len(df)}, klijenata: {df['client'].nunique()}")
    print(f"Event log redaka: {len(ev)}")
    print(ev.head().to_string())
