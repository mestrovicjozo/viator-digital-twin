"""Faza 6 — Backtest.

Cutoff = 2024-12. Treniraj sve modele na <=cutoff, simuliraj od cutoff+1
do max(activation), usporedi P10/P50/P90 sa stvarnim ostvarenim brojevima.
"""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
import numpy as np

from .data_loader import load_enriched_contracts
from .archetypes import fit_archetypes
from .macro import load_macro
from .behavior import build_monthly_panel, fit_behavior
from .arrivals import fit_arrival_model
from .agent import initialize_agents_from_state
from .simulator import run_simulation
from .config import DEFAULT_CUTOFF


@dataclass
class BacktestReport:
    cutoff: pd.Period
    horizon: int
    comparison: pd.DataFrame      # month, actual, p10, p50, p90, mean
    mape_p50: float
    coverage_p10_p90: float
    raw_sim: object               # SimResult


def actual_new_contracts(df: pd.DataFrame, start: pd.Period, end: pd.Period) -> pd.Series:
    """Broj stvarnih novih ugovora po mjesecu u [start, end]."""
    work = df.copy()
    work["m"] = work["activation"].dt.to_period("M")
    mask = (work["m"] >= start) & (work["m"] <= end)
    s = work.loc[mask].groupby("m").size()
    return s.reindex(pd.period_range(start, end, freq="M"), fill_value=0)


def aggregate_metrics(report: "BacktestReport", actual: pd.Series) -> dict:
    """Kvartalna i kumulativna evaluacija — mjesecni sum je iredeucibilno lumpast
    (obnove dolaze u serijama), pa se model posteno mjeri na kvartalu/kumulativu.
    """
    mp = report.raw_sim.monthly_panel[["run", "month", "new_contracts"]].copy()
    months = sorted(mp["month"].unique())
    piv = mp.pivot_table(index="run", columns="month",
                         values="new_contracts", fill_value=0)[months]

    # kumulativno
    cum = piv.cumsum(axis=1)
    act_cum = actual.cumsum()
    fin = months[-1]
    p10, p50, p90 = np.percentile(cum[fin], [10, 50, 90])
    cum_err = abs(p50 - act_cum[fin]) / act_cum[fin]

    # kvartalno
    qmap = {m: f"{m.year}Q{(m.month - 1) // 3 + 1}" for m in months}
    mp["q"] = mp["month"].map(qmap)
    qrun = mp.groupby(["run", "q"])["new_contracts"].sum().reset_index()
    act_q = pd.Series(actual.values, index=[qmap[m] for m in months]).groupby(level=0).sum()
    cov_q, mape_q, q_rows = [], [], []
    for q in sorted(act_q.index):
        vals = qrun[qrun["q"] == q]["new_contracts"].values
        a, b, c = np.percentile(vals, [10, 50, 90])
        ok = a <= act_q[q] <= c
        cov_q.append(ok); mape_q.append(abs(b - act_q[q]) / act_q[q])
        q_rows.append((q, int(act_q[q]), a, b, c, ok))

    return {
        "quarterly_rows": q_rows,
        "quarterly_mape": float(np.mean(mape_q)),
        "quarterly_coverage": float(np.mean(cov_q)),
        "cum_actual": int(act_cum[fin]), "cum_p10": p10, "cum_p50": p50, "cum_p90": p90,
        "cum_error": float(cum_err),
    }


def run_backtest(
    cutoff: pd.Period | str = DEFAULT_CUTOFF,
    n_runs: int = 1000,
    horizon: int = 12,
) -> BacktestReport:
    cutoff = pd.Period(cutoff, freq="M") if isinstance(cutoff, str) else cutoff
    df = load_enriched_contracts()
    macro = load_macro()

    # treniraj sve modele na <=cutoff
    _, feats = fit_archetypes(df, cutoff=cutoff)
    archetypes = feats[["archetype"]]
    panel = build_monthly_panel(df, archetypes, macro, cutoff=cutoff)
    behavior = fit_behavior(panel)
    arrivals = fit_arrival_model(df, archetypes, macro, cutoff=cutoff)

    agents = initialize_agents_from_state(df, archetypes, as_of=cutoff)
    macro_future = macro.loc[(cutoff + 1):]

    sim = run_simulation(
        agents, behavior, arrivals, macro_future,
        horizon=horizon, n_runs=n_runs,
        scenario_name=f"backtest_cutoff_{cutoff}",
    )

    # stvarni: od cutoff+1 do min(cutoff+horizon, max_dostupni)
    sim_months = list(macro_future.index[:horizon])
    actual = actual_new_contracts(df, sim_months[0], sim_months[-1])

    # P10/P50/P90 simulacije
    summ = sim.summary_by_month()
    pred = (
        summ[summ["metric"] == "new_contracts"]
        .set_index("month")[["p10", "p50", "p90", "mean"]]
    )

    comparison = pd.DataFrame({
        "actual": actual,
        "p10": pred["p10"], "p50": pred["p50"], "p90": pred["p90"],
        "mean": pred["mean"],
    })

    # metrike
    mask = (comparison["actual"] > 0) & (comparison["p50"] > 0)
    if mask.any():
        mape_p50 = float(
            ((comparison.loc[mask, "actual"] - comparison.loc[mask, "p50"]).abs()
             / comparison.loc[mask, "actual"]).mean()
        )
    else:
        mape_p50 = float("nan")

    coverage = float(
        ((comparison["actual"] >= comparison["p10"])
         & (comparison["actual"] <= comparison["p90"])).mean()
    )

    return BacktestReport(
        cutoff=cutoff, horizon=horizon, comparison=comparison,
        mape_p50=mape_p50, coverage_p10_p90=coverage, raw_sim=sim,
    )


if __name__ == "__main__":
    rep = run_backtest(cutoff="2024-12", n_runs=1000, horizon=17)
    df = load_enriched_contracts()
    months = list(rep.comparison.index)
    actual = actual_new_contracts(df, months[0], months[-1])
    agg = aggregate_metrics(rep, actual)

    print(f"Backtest cutoff: {rep.cutoff}, horizont: {rep.horizon} mj")
    print()
    print(rep.comparison.round(1).to_string())
    print()
    print(f"[MJESECNO]  MAPE(P50): {rep.mape_p50*100:.1f}%  |  "
          f"Coverage: {rep.coverage_p10_p90*100:.1f}%  (sum lumpast — info)")
    print()
    print("[KVARTALNO]  (relevantna rezolucija za planiranje)")
    print(f"{'kvartal':8s} {'stvarno':>8s} {'P10':>6s} {'P50':>6s} {'P90':>6s}  pokr")
    for q, a, p10, p50, p90, ok in agg["quarterly_rows"]:
        print(f"{q:8s} {a:8d} {p10:6.0f} {p50:6.0f} {p90:6.0f}  {'DA' if ok else 'ne'}")
    print(f"  -> MAPE(P50): {agg['quarterly_mape']*100:.1f}%  |  "
          f"Coverage: {agg['quarterly_coverage']*100:.0f}%  (cilj ~80%)")
    print()
    print(f"[KUMULATIVNO {rep.horizon}mj]  stvarno={agg['cum_actual']}  "
          f"P50={agg['cum_p50']:.0f}  (P10={agg['cum_p10']:.0f}, P90={agg['cum_p90']:.0f})  "
          f"greska={agg['cum_error']*100:.1f}%")
