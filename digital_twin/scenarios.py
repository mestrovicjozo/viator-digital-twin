"""Faza 5 — Scenariji + intervencije.

Tri tipa:
- macro shock (modificira `macro_future`)
- policy override (mijenja behavior atribute ugovora: min/max trajanje, km cap)
- composition tweak (mijenja `archetype_marginal` u arrivals)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
import pandas as pd
import numpy as np

from .arrivals import ArrivalModel


@dataclass
class Scenario:
    name: str
    description: str
    macro_shocks: dict = field(default_factory=dict)
    """`{indicator: (start_month, end_month, delta_or_multiplier, mode)}`
    mode: 'add' ili 'mult'."""
    policy_overrides: dict = field(default_factory=dict)
    """`{min_duration_months, max_duration_months, max_monthly_km}`"""
    composition_tweak: dict = field(default_factory=dict)
    """`{archetype: multiplier}` na marginalu novih klijenata."""

    def apply_macro(self, macro_future: pd.DataFrame) -> pd.DataFrame:
        m = macro_future.copy()
        for ind, (start, end, delta, mode) in self.macro_shocks.items():
            if ind not in m.columns:
                continue
            sp = pd.Period(start, freq="M")
            ep = pd.Period(end, freq="M")
            mask = (m.index >= sp) & (m.index <= ep)
            if mode == "add":
                m.loc[mask, ind] = m.loc[mask, ind] + delta
            elif mode == "mult":
                m.loc[mask, ind] = m.loc[mask, ind] * delta
        return m

    def apply_arrivals(self, arrivals: ArrivalModel) -> ArrivalModel:
        if not self.composition_tweak:
            return arrivals
        new_am = deepcopy(arrivals)
        marg = dict(new_am.archetype_marginal)
        for arch, mult in self.composition_tweak.items():
            if arch in marg:
                marg[arch] = marg[arch] * mult
        # renormalize
        total = sum(marg.values()) or 1.0
        new_am.archetype_marginal = {k: v / total for k, v in marg.items()}
        return new_am


# Preset scenariji ───────────────────────────────────────────────
def baseline() -> Scenario:
    return Scenario(
        name="Baseline",
        description="DZS trend bez intervencija.",
    )


def recession_2026() -> Scenario:
    return Scenario(
        name="Recesija",
        description="CPI +5pp, nezaposlenost +3pp, pad pouzdanja, kroz cijeli horizont.",
        macro_shocks={
            "cpi": ("2025-01", "2027-12", 5.0, "add"),
            "unemp": ("2025-01", "2027-12", 3.0, "add"),
            "cci": ("2025-01", "2027-12", -10.0, "add"),
            "retail": ("2025-01", "2027-12", 0.92, "mult"),
        },
    )


def tourism_boom() -> Scenario:
    return Scenario(
        name="Turisticki boom",
        description="Turisticka nocenja +25% Q2-Q3, retail +5%.",
        macro_shocks={
            "tourism": ("2025-04", "2026-09", 1.25, "mult"),
            "retail": ("2025-04", "2026-09", 1.05, "mult"),
        },
    )


def ev_push() -> Scenario:
    return Scenario(
        name="EV push",
        description="+30% premium dolazaka (kroz EV ponudu).",
        composition_tweak={"Premium Single-Shot": 1.30, "Premium Loyalist": 1.30},
    )


def short_contracts_policy() -> Scenario:
    return Scenario(
        name="Kratki ugovori",
        description="Min trajanje smanjeno s 11 na 6 mj.",
        policy_overrides={"min_duration_months": 6},
    )


def fuel_crisis() -> Scenario:
    return Scenario(
        name="Krizna goriva",
        description="CPI +3pp kroz horizont, jaka kapica na km.",
        macro_shocks={
            "cpi": ("2025-01", "2027-12", 3.0, "add"),
        },
        policy_overrides={"max_monthly_km": 2500},
    )


PRESETS = {
    "baseline": baseline,
    "recession_2026": recession_2026,
    "tourism_boom": tourism_boom,
    "ev_push": ev_push,
    "short_contracts": short_contracts_policy,
    "fuel_crisis": fuel_crisis,
}


def get_preset(name: str) -> Scenario:
    if name not in PRESETS:
        raise KeyError(f"Unknown scenario: {name}. Available: {list(PRESETS)}")
    return PRESETS[name]()


if __name__ == "__main__":
    print("Available scenariji:")
    for k in PRESETS:
        sc = PRESETS[k]()
        print(f"  - {k}: {sc.description}")
