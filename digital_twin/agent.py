"""Agent stanje + per-tick decision logika."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .behavior import BehaviorModels, SEGMENTS
from .config import CHURN_THRESHOLD_MONTHS, MAX_ACTIVE_CONTRACTS_PER_AGENT


@dataclass
class Agent:
    client_id: str
    archetype: str
    active_end_months: list[pd.Period] = field(default_factory=list)
    total_contracts: int = 0
    last_action_month: pd.Period | None = None
    seg_counts: dict[str, int] = field(default_factory=lambda: {s: 0 for s in SEGMENTS})
    churned: bool = False
    history: list[dict] = field(default_factory=list)

    @property
    def active_contracts(self) -> int:
        return len(self.active_end_months)

    def expire(self, current_month: pd.Period) -> None:
        self.active_end_months = [m for m in self.active_end_months if m > current_month]

    def state_dict(self, current_month: pd.Period) -> dict[str, float]:
        msla = (
            (current_month - self.last_action_month).n
            if self.last_action_month is not None else 0
        )
        tot = max(self.total_contracts, 1)
        return {
            "active_contracts": float(self.active_contracts),
            "months_since_last_action": float(msla),
            "total_contracts_to_date": float(self.total_contracts),
            "pct_premium_so_far": self.seg_counts["premium"] / tot,
            "pct_commercial_so_far": self.seg_counts["commercial"] / tot,
            "pct_standard_so_far": self.seg_counts["standard"] / tot,
        }

    def tick(
        self, month: pd.Period, behavior: BehaviorModels, macro_row: pd.Series,
        rng: np.random.Generator,
        policy_overrides: dict | None = None,
    ) -> str:
        """Jedan mjesecni korak. Vrati izvrsenu akciju."""
        self.expire(month)
        if self.churned:
            return "churned"

        # churn po dugotrajnoj neaktivnosti
        if self.last_action_month is not None:
            inactive = (month - self.last_action_month).n
            if inactive > CHURN_THRESHOLD_MONTHS and self.active_contracts == 0:
                self.churned = True
                return "churn"

        # hard cap aktivnih ugovora
        if self.active_contracts >= MAX_ACTIVE_CONTRACTS_PER_AGENT:
            return "capped"

        state = self.state_dict(month)
        t_idx = behavior.t_for_month(month)
        action = behavior.sample_action(self.archetype, state, macro_row, rng, t_index=t_idx)

        if action != "new_contract":
            return action

        # uzorkuj atribute ugovora
        seg = behavior.sample_segment(self.archetype, state, macro_row, rng, t_index=t_idx)
        dur = behavior.sample_duration(self.archetype, seg, state, macro_row, rng, t_index=t_idx)
        km = behavior.sample_km(self.archetype, seg, rng)

        # policy overrides (npr. min/max trajanje)
        if policy_overrides:
            min_d = policy_overrides.get("min_duration_months")
            max_d = policy_overrides.get("max_duration_months")
            if min_d is not None and dur < min_d:
                dur = min_d
            if max_d is not None and dur > max_d:
                dur = max_d
            cap_km = policy_overrides.get("max_monthly_km")
            if cap_km is not None and km > cap_km:
                km = cap_km

        end_month = month + dur
        self.active_end_months.append(end_month)
        self.total_contracts += 1
        self.last_action_month = month
        self.seg_counts[seg] += 1

        self.history.append({
            "month": month, "segment": seg, "duration": dur, "km": km, "end": end_month,
        })
        return action


def initialize_agents_from_state(
    df: pd.DataFrame, archetypes: pd.DataFrame, as_of: pd.Period,
) -> list[Agent]:
    """Konstruira agente s aktualnim stanjem na `as_of` mjesec.

    Svaki klijent = jedan agent; iz njegove povijesti rekonstruira
    aktivne ugovore i seg counts.
    """
    work = df.copy()
    work["activation_month"] = work["activation"].dt.to_period("M")
    work = work[work["activation_month"] <= as_of]

    agents = []
    for client, g in work.groupby("client"):
        if client not in archetypes.index:
            continue
        a = Agent(client_id=client, archetype=archetypes.loc[client, "archetype"])
        for _, ev in g.iterrows():
            seg = ev["segment"]
            if seg in a.seg_counts:
                a.seg_counts[seg] += 1
            a.total_contracts += 1
            a.last_action_month = ev["activation_month"]
            end_m = (
                pd.Period(ev["end_by_activation"], freq="M")
                if pd.notna(ev["end_by_activation"]) else ev["activation_month"]
            )
            if end_m > as_of:
                a.active_end_months.append(end_m)
        agents.append(a)
    return agents
