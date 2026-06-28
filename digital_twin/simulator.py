"""Faza 4 — Monte Carlo simulator engine (vektorizirani)."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .agent import Agent, initialize_agents_from_state
from .arrivals import ArrivalModel
from .behavior import BehaviorModels, SEGMENTS
from .config import (
    DEFAULT_N_RUNS, DEFAULT_HORIZON_MONTHS, DEFAULT_SEED,
    CHURN_THRESHOLD_MONTHS, MAX_ACTIVE_CONTRACTS_PER_AGENT,
)


# Procijenjeni mjesecni prihod po segmentu (EUR) — koristi se kao proxy
REVENUE_PER_CONTRACT_PER_MONTH = {
    "standard": 450,
    "premium": 850,
    "commercial": 600,
}


@dataclass
class SimResult:
    """Agregirani rezultati N runova."""
    monthly_panel: pd.DataFrame   # (run, month, metric)
    agent_panel: pd.DataFrame     # (run, client_id, month, action)
    scenario_name: str
    macro_used: pd.DataFrame

    def summary_by_month(self) -> pd.DataFrame:
        """Vrati P10/P50/P90 + mean po mjesecu, po metrici."""
        metrics = [c for c in self.monthly_panel.columns if c not in ("run", "month")]
        out_frames = []
        for m in metrics:
            grp = self.monthly_panel.groupby("month")[m]
            df = pd.DataFrame({
                "p10": grp.quantile(0.10),
                "p50": grp.quantile(0.50),
                "p90": grp.quantile(0.90),
                "mean": grp.mean(),
            })
            df["metric"] = m
            df = df.reset_index()
            out_frames.append(df)
        return pd.concat(out_frames, ignore_index=True)


def _empty_monthly_record(run: int, month: pd.Period) -> dict:
    return {
        "run": run, "month": month,
        "active_contracts": 0, "new_contracts": 0,
        "churned": 0, "active_agents": 0,
        "seg_standard": 0, "seg_premium": 0, "seg_commercial": 0,
        "avg_duration": 0.0, "avg_km": 0.0,
        "revenue_estimate": 0.0,
    }


def run_simulation(
    initial_agents: list[Agent],
    behavior: BehaviorModels,
    arrivals: ArrivalModel,
    macro_future: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON_MONTHS,
    n_runs: int = DEFAULT_N_RUNS,
    policy_overrides: dict | None = None,
    scenario_name: str = "baseline",
    seed: int = DEFAULT_SEED,
) -> SimResult:
    """Pokreni simulaciju `n_runs` Monte Carlo runova kroz `horizon` mjeseci."""
    months = list(macro_future.index[:horizon])
    monthly_rows: list[dict] = []
    agent_rows: list[dict] = []

    action_classes = list(behavior.action_encoder.classes_)
    seg_classes = list(behavior.segment_encoder.classes_)
    dur_classes = list(behavior.duration_encoder.classes_)

    for run in range(n_runs):
        rng = np.random.default_rng(seed + run)
        agents = [deepcopy(a) for a in initial_agents]

        for t, month in enumerate(months):
            macro_row = macro_future.loc[month]
            t_idx = behavior.t_for_month(month)

            # 1) Expire i churn check
            for a in agents:
                a.expire(month)
            for a in agents:
                if not a.churned and a.last_action_month is not None:
                    if (month - a.last_action_month).n > CHURN_THRESHOLD_MONTHS and a.active_contracts == 0:
                        a.churned = True
                        agent_rows.append({
                            "run": run, "month": month, "client_id": a.client_id,
                            "archetype": a.archetype, "action": "churn",
                        })

            # 2) Aktivni agenti — batch decision
            eligible = [
                a for a in agents
                if not a.churned and a.active_contracts < MAX_ACTIVE_CONTRACTS_PER_AGENT
            ]
            archs = [a.archetype for a in eligible]
            states = [a.state_dict(month) for a in eligible]

            if eligible:
                probs = behavior.batch_action_probs(archs, states, macro_row, t_idx)
                u = rng.random(len(eligible))
                # cumulative sampling
                cum = probs.cumsum(axis=1)
                action_ids = (u[:, None] < cum).argmax(axis=1)
                actions = np.array(action_classes)[action_ids]
            else:
                actions = np.array([])

            # 3) Za sve s 'new_contract' batch sample segment/duration/km
            new_indices = np.where(actions == "new_contract")[0]
            new_contracts_this_month = 0
            seg_this_month = {"standard": 0, "premium": 0, "commercial": 0}
            durations: list[int] = []
            kms: list[float] = []

            if len(new_indices) > 0:
                sub_archs = [archs[i] for i in new_indices]
                sub_states = [states[i] for i in new_indices]
                seg_probs = behavior.batch_segment_probs(sub_archs, sub_states, macro_row, t_idx)
                u2 = rng.random(len(new_indices))
                seg_ids = (u2[:, None] < seg_probs.cumsum(axis=1)).argmax(axis=1)
                segs = [seg_classes[i] for i in seg_ids]

                dur_probs = behavior.batch_duration_probs(sub_archs, segs, sub_states, macro_row, t_idx)
                u3 = rng.random(len(new_indices))
                dur_ids = (u3[:, None] < dur_probs.cumsum(axis=1)).argmax(axis=1)
                durs = [int(dur_classes[i]) for i in dur_ids]

                # km — i dalje po-agentu jer je rng.normal per-call
                kms_arr = [behavior.sample_km(arch, seg, rng) for arch, seg in zip(sub_archs, segs)]

                # primijeni policy overrides
                if policy_overrides:
                    min_d = policy_overrides.get("min_duration_months")
                    max_d = policy_overrides.get("max_duration_months")
                    cap_km = policy_overrides.get("max_monthly_km")
                    if min_d is not None:
                        durs = [max(d, min_d) for d in durs]
                    if max_d is not None:
                        durs = [min(d, max_d) for d in durs]
                    if cap_km is not None:
                        kms_arr = [min(k, cap_km) for k in kms_arr]

                # zapisi u agente
                for idx_local, i_eligible in enumerate(new_indices):
                    a = eligible[i_eligible]
                    seg = segs[idx_local]
                    dur = durs[idx_local]
                    km = kms_arr[idx_local]
                    end_m = month + dur
                    a.active_end_months.append(end_m)
                    a.total_contracts += 1
                    a.last_action_month = month
                    a.seg_counts[seg] += 1
                    a.history.append({
                        "month": month, "segment": seg, "duration": dur, "km": km, "end": end_m,
                    })
                    new_contracts_this_month += 1
                    seg_this_month[seg] += 1
                    durations.append(dur)
                    kms.append(km)
                    agent_rows.append({
                        "run": run, "month": month, "client_id": a.client_id,
                        "archetype": a.archetype, "action": "new_contract",
                    })

            # 4) Arrivals — novi klijenti
            t_idx_arr = arrivals.t_for_month(month)
            new_archetypes = arrivals.sample_arrivals(macro_row, rng, t_index=t_idx_arr)

            if new_archetypes:
                # batch segment/duration za nove (state je prazno)
                empty_states = [{c: 0.0 for c in [
                    "active_contracts", "months_since_last_action",
                    "total_contracts_to_date", "pct_premium_so_far",
                    "pct_commercial_so_far", "pct_standard_so_far",
                ]}] * len(new_archetypes)
                seg_probs = behavior.batch_segment_probs(new_archetypes, empty_states, macro_row, t_idx)
                u4 = rng.random(len(new_archetypes))
                seg_ids = (u4[:, None] < seg_probs.cumsum(axis=1)).argmax(axis=1)
                new_segs = [seg_classes[i] for i in seg_ids]
                dur_probs = behavior.batch_duration_probs(new_archetypes, new_segs, empty_states, macro_row, t_idx)
                u5 = rng.random(len(new_archetypes))
                dur_ids = (u5[:, None] < dur_probs.cumsum(axis=1)).argmax(axis=1)
                new_durs = [int(dur_classes[i]) for i in dur_ids]
                new_kms = [behavior.sample_km(a, s, rng) for a, s in zip(new_archetypes, new_segs)]
                if policy_overrides:
                    md = policy_overrides.get("min_duration_months")
                    if md is not None:
                        new_durs = [max(d, md) for d in new_durs]

                for i, (arch, seg, dur, km) in enumerate(zip(new_archetypes, new_segs, new_durs, new_kms)):
                    new_a = Agent(
                        client_id=f"SIM-R{run}-{month}-{i}",
                        archetype=arch, last_action_month=month,
                    )
                    end_m = month + dur
                    new_a.active_end_months.append(end_m)
                    new_a.total_contracts += 1
                    new_a.seg_counts[seg] += 1
                    new_a.history.append({
                        "month": month, "segment": seg, "duration": dur, "km": km, "end": end_m,
                    })
                    agents.append(new_a)
                    new_contracts_this_month += 1
                    seg_this_month[seg] += 1
                    durations.append(dur)
                    kms.append(km)
                    agent_rows.append({
                        "run": run, "month": month, "client_id": new_a.client_id,
                        "archetype": arch, "action": "new_client",
                    })

            # agregati
            active_contracts = sum(a.active_contracts for a in agents)
            active_agents = sum(1 for a in agents if a.active_contracts > 0)
            churned = sum(1 for a in agents if a.churned)
            revenue = sum(
                seg_this_month[s] * REVENUE_PER_CONTRACT_PER_MONTH[s]
                for s in seg_this_month
            ) + sum(
                a.active_contracts * 0  # vec sracunato kroz nove; ovdje 0 da ne dupliciramo
                for a in agents
            )
            # bolji proxy: ukupan aktivan prihod = za svaki aktivan ugovor primijeni stopu
            # (aproksimacija: koristimo prosjecnu stopu po segmentu mixu agenta)
            active_rev = 0.0
            for a in agents:
                if not a.history:
                    continue
                # weight po posljednjim segmentima u njegovoj history (proxy)
                for ev in a.history[-a.active_contracts:] if a.active_contracts else []:
                    active_rev += REVENUE_PER_CONTRACT_PER_MONTH.get(ev["segment"], 500)

            monthly_rows.append({
                "run": run, "month": month,
                "active_contracts": active_contracts,
                "new_contracts": new_contracts_this_month,
                "churned": churned,
                "active_agents": active_agents,
                "seg_standard": seg_this_month["standard"],
                "seg_premium": seg_this_month["premium"],
                "seg_commercial": seg_this_month["commercial"],
                "avg_duration": float(np.mean(durations)) if durations else 0.0,
                "avg_km": float(np.mean(kms)) if kms else 0.0,
                "revenue_estimate": float(active_rev),
            })

    monthly = pd.DataFrame(monthly_rows)
    agents_df = pd.DataFrame(agent_rows)
    return SimResult(
        monthly_panel=monthly,
        agent_panel=agents_df,
        scenario_name=scenario_name,
        macro_used=macro_future.iloc[:horizon].copy(),
    )


if __name__ == "__main__":
    from .data_loader import load_enriched_contracts
    from .archetypes import fit_archetypes
    from .macro import load_macro
    from .behavior import build_monthly_panel, fit_behavior
    from .arrivals import fit_arrival_model
    from .config import DEFAULT_CUTOFF

    df = load_enriched_contracts()
    cutoff = pd.Period(DEFAULT_CUTOFF, freq="M")
    macro = load_macro()

    print("Fit archetypes + behavior + arrivals ...")
    _, feats = fit_archetypes(df, cutoff=cutoff)
    archetypes = feats[["archetype"]]
    panel = build_monthly_panel(df, archetypes, macro, cutoff=cutoff)
    behavior = fit_behavior(panel)
    arrivals = fit_arrival_model(df, archetypes, macro, cutoff=cutoff)

    print("Initialize agents at cutoff ...")
    agents = initialize_agents_from_state(df, archetypes, as_of=cutoff)
    print(f"  {len(agents)} agenata, "
          f"{sum(a.active_contracts for a in agents)} aktivnih ugovora")

    print("Run simulation 12 mj, 30 runova ...")
    macro_future = macro.loc[(cutoff + 1):]
    res = run_simulation(
        agents, behavior, arrivals, macro_future,
        horizon=12, n_runs=30,
    )
    print(f"  Done. monthly rows: {len(res.monthly_panel)}, "
          f"agent events: {len(res.agent_panel)}")
    print()
    summ = res.summary_by_month()
    pivot = summ[summ["metric"] == "new_contracts"].pivot_table(
        index="month", columns="metric", values=["p10", "p50", "p90"]
    )
    print("New contracts per month (P10/P50/P90):")
    print(pivot.round(1).to_string())
