"""Streamlit dashboard — Viator Digital Twin."""
from __future__ import annotations
import warnings

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.simplefilter("ignore")

from digital_twin.data_loader import load_enriched_contracts
from digital_twin.archetypes import fit_archetypes, ARCHETYPE_FEATURES
from digital_twin.macro import load_macro
from digital_twin.behavior import build_monthly_panel, fit_behavior
from digital_twin.arrivals import fit_arrival_model
from digital_twin.agent import initialize_agents_from_state
from digital_twin.simulator import run_simulation
from digital_twin.scenarios import PRESETS, Scenario, baseline
from digital_twin.backtest import run_backtest
from digital_twin.config import DEFAULT_CUTOFF, DEFAULT_HORIZON_MONTHS


# ─────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Viator Digital Twin", page_icon="🤖", layout="wide")

ARCHETYPE_COLORS = px.colors.qualitative.Set2


# ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_core(cutoff_str: str):
    cutoff = pd.Period(cutoff_str, freq="M")
    df = load_enriched_contracts()
    macro = load_macro()
    arch_model, feats = fit_archetypes(df, cutoff=cutoff)
    archetypes = feats[["archetype"]]
    panel = build_monthly_panel(df, archetypes, macro, cutoff=cutoff)
    behavior = fit_behavior(panel)
    arrivals = fit_arrival_model(df, archetypes, macro, cutoff=cutoff)
    return df, macro, feats, archetypes, panel, behavior, arrivals, cutoff


@st.cache_data
def run_sim_cached(
    cutoff_str: str, scenario_key: str, horizon: int, n_runs: int,
    macro_overrides: dict, policy_overrides: dict, composition_tweak: dict,
):
    df, macro, feats, archetypes, panel, behavior, arrivals, cutoff = load_core(cutoff_str)

    # build scenario
    if scenario_key == "custom":
        sc = Scenario(
            name="Custom",
            description="User-defined scenario",
            macro_shocks=macro_overrides,
            policy_overrides=policy_overrides,
            composition_tweak=composition_tweak,
        )
    else:
        sc = PRESETS[scenario_key]()
        # ako su uz preset dodani user overrides, primijeni ih kao addon
        sc.policy_overrides = {**sc.policy_overrides, **policy_overrides}

    macro_future = macro.loc[(cutoff + 1):]
    macro_future = sc.apply_macro(macro_future)
    arrivals_s = sc.apply_arrivals(arrivals)
    agents = initialize_agents_from_state(df, archetypes, as_of=cutoff)

    return run_simulation(
        agents, behavior, arrivals_s, macro_future,
        horizon=horizon, n_runs=n_runs,
        policy_overrides=sc.policy_overrides,
        scenario_name=sc.name,
    ), sc


@st.cache_data
def run_backtest_cached(cutoff_str: str, n_runs: int, horizon: int):
    return run_backtest(cutoff=cutoff_str, n_runs=n_runs, horizon=horizon)


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
st.sidebar.title("🤖 Viator Digital Twin")
st.sidebar.markdown("Agent-based simulator klijenata pod DZS scenarijima.")
st.sidebar.markdown("---")

cutoff_str = st.sidebar.text_input("Cutoff (YYYY-MM)", value=DEFAULT_CUTOFF)
horizon = st.sidebar.slider("Horizont simulacije (mj)", 3, 36, DEFAULT_HORIZON_MONTHS)
n_runs = st.sidebar.slider("Monte Carlo runova", 30, 500, 50, step=10)

st.sidebar.markdown("### Scenario")
scenario_key = st.sidebar.selectbox(
    "Preset",
    options=list(PRESETS.keys()),
    format_func=lambda k: PRESETS[k]().name,
)

st.sidebar.markdown("### Policy override (na bilo koji preset)")
min_dur = st.sidebar.slider("Min trajanje (mj)", 1, 24, 11)
max_km = st.sidebar.slider("Max km/mj", 1500, 6000, 6000, step=500)

policy_overrides = {}
if min_dur != 11:
    policy_overrides["min_duration_months"] = min_dur
if max_km < 6000:
    policy_overrides["max_monthly_km"] = max_km

# ─────────────────────────────────────────────────────────────────
df, macro, feats, archetypes, panel, behavior, arrivals, cutoff = load_core(cutoff_str)

st.title("Viator Digital Twin")
st.markdown(
    f"**Cutoff:** {cutoff} | **Klijenata u treningu:** {len(feats)} | "
    f"**Arhetipova:** {feats['archetype'].nunique()} | **Horizont:** {horizon} mj | "
    f"**MC runova:** {n_runs}"
)

# ─────────────────────────────────────────────────────────────────
tab_arche, tab_sim, tab_agents, tab_macro, tab_backtest = st.tabs(
    ["🧬 Arhetipovi", "🎲 Simulacija", "👥 Per-agent drill", "📈 Makro", "🔬 Backtest"]
)


# ─── Arhetipovi tab ───────────────────────────────────────────
with tab_arche:
    st.subheader("PCA 2D mapa klijenata")
    fig = px.scatter(
        feats.reset_index(), x="pca_x", y="pca_y", color="archetype",
        hover_data=["client", "total_contracts", "avg_duration_months"],
        color_discrete_sequence=ARCHETYPE_COLORS,
        title="Klijenti u 2D PCA prostoru, obojeni po naucenom arhetipu",
        height=480,
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color="white")))
    fig.update_layout(template="plotly_dark", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Karakteristike arhetipova (centroidne vrijednosti)")
    summary = feats.groupby("archetype")[ARCHETYPE_FEATURES].mean().round(2)
    summary.insert(0, "n_klijenata", feats["archetype"].value_counts())
    st.dataframe(summary.sort_values("n_klijenata", ascending=False), width="stretch")

    st.subheader("Primjeri klijenata po arhetipu")
    for arch in sorted(feats["archetype"].unique()):
        sub = feats[feats["archetype"] == arch].nlargest(3, "total_contracts")[
            ["total_contracts", "avg_duration_months", "pct_premium", "pct_commercial", "active_contracts"]
        ]
        with st.expander(f"**{arch}** ({len(feats[feats['archetype']==arch])} klijenata)"):
            st.dataframe(sub, width="stretch")


# ─── Simulation tab ────────────────────────────────────────────
with tab_sim:
    with st.spinner("Pokrecem Monte Carlo simulaciju..."):
        sim, scenario = run_sim_cached(
            cutoff_str, scenario_key, horizon, n_runs,
            macro_overrides={}, policy_overrides=policy_overrides,
            composition_tweak={},
        )

    st.success(f"**Scenarij:** {scenario.name} — {scenario.description}")

    summ = sim.summary_by_month()

    # ── 1. Fan chart — new contracts ─────────────────────────
    st.subheader("📈 Novi ugovori po mjesecu (P10/P50/P90)")
    nc = summ[summ["metric"] == "new_contracts"].copy()
    nc["month_ts"] = nc["month"].dt.to_timestamp()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=nc["month_ts"], y=nc["p90"], mode="lines",
        line=dict(color="#22c55e", width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=nc["month_ts"], y=nc["p10"], mode="lines",
        line=dict(color="#22c55e", width=0), fill="tonexty",
        fillcolor="rgba(34,197,94,0.18)", name="P10-P90",
    ))
    fig.add_trace(go.Scatter(
        x=nc["month_ts"], y=nc["p50"], mode="lines+markers",
        line=dict(color="#22c55e", width=3), name="P50 (median)",
    ))
    fig.update_layout(
        template="plotly_dark", height=380,
        yaxis_title="Broj novih ugovora", xaxis_title=None,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    # ── 2. Aktivni ugovori + segment mix ─────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Aktivni ugovori u svakom mjesecu")
        ac = summ[summ["metric"] == "active_contracts"].copy()
        ac["month_ts"] = ac["month"].dt.to_timestamp()
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=ac["month_ts"], y=ac["p90"], line=dict(width=0), showlegend=False))
        fig2.add_trace(go.Scatter(x=ac["month_ts"], y=ac["p10"], line=dict(width=0), fill="tonexty",
                                  fillcolor="rgba(245,158,11,0.2)", name="P10-P90"))
        fig2.add_trace(go.Scatter(x=ac["month_ts"], y=ac["p50"], mode="lines+markers",
                                  line=dict(color="#f59e0b", width=3), name="P50"))
        fig2.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig2, width="stretch")

    with col2:
        st.subheader("Segment mix novih ugovora (P50)")
        seg_data = pd.DataFrame({
            "month": summ[summ["metric"] == "seg_standard"]["month"].dt.to_timestamp().values,
            "standard": summ[summ["metric"] == "seg_standard"]["p50"].values,
            "premium": summ[summ["metric"] == "seg_premium"]["p50"].values,
            "commercial": summ[summ["metric"] == "seg_commercial"]["p50"].values,
        })
        fig3 = go.Figure()
        for col, color in zip(["standard", "premium", "commercial"],
                              ["#94a3b8", "#22d3ee", "#a855f7"]):
            fig3.add_trace(go.Scatter(
                x=seg_data["month"], y=seg_data[col],
                mode="lines", stackgroup="one", name=col,
                fillcolor=color, line=dict(width=0.5, color=color),
            ))
        fig3.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig3, width="stretch")

    # ── 3. Distribucija ukupnog prihoda na kraju horizonta ──
    st.subheader("💰 Distribucija ukupnog procijenjenog prihoda kroz horizont")
    rev = sim.monthly_panel.groupby("run")["revenue_estimate"].sum()
    fig4 = go.Figure()
    fig4.add_trace(go.Histogram(
        x=rev.values, nbinsx=30, marker=dict(color="#22c55e"),
        opacity=0.85,
    ))
    fig4.add_vline(x=rev.median(), line_dash="dash", line_color="white",
                   annotation_text=f"median: €{rev.median():,.0f}")
    fig4.update_layout(
        template="plotly_dark", height=300,
        xaxis_title="Ukupan procijenjeni prihod (EUR)",
        yaxis_title="Broj runova",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig4, width="stretch")

    # ── 4. Side-by-side vs baseline ──────────────────────────
    if scenario_key != "baseline":
        st.subheader("🔁 Usporedba s baseline scenarijom")
        base_sim, _ = run_sim_cached(
            cutoff_str, "baseline", horizon, n_runs,
            macro_overrides={}, policy_overrides={}, composition_tweak={},
        )
        base_summ = base_sim.summary_by_month()
        nc_base = base_summ[base_summ["metric"] == "new_contracts"]
        nc_curr = summ[summ["metric"] == "new_contracts"]

        fig5 = go.Figure()
        fig5.add_trace(go.Scatter(
            x=nc_base["month"].dt.to_timestamp(), y=nc_base["p50"],
            mode="lines", name="Baseline P50", line=dict(color="#6b7280", width=2),
        ))
        fig5.add_trace(go.Scatter(
            x=nc_curr["month"].dt.to_timestamp(), y=nc_curr["p50"],
            mode="lines", name=f"{scenario.name} P50",
            line=dict(color="#22c55e", width=3),
        ))
        fig5.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig5, width="stretch")

        delta_total = int(nc_curr["mean"].sum() - nc_base["mean"].sum())
        st.metric(
            "Razlika u ukupnom broju ugovora (kroz horizont)",
            f"{delta_total:+d}",
            delta_color="normal" if delta_total >= 0 else "inverse",
        )


# ─── Per-agent drill tab ───────────────────────────────────────
with tab_agents:
    st.subheader("Pojedinacni agenti i njihove trajektorije")
    if "sim" not in dir():
        st.info("Otvori 'Simulacija' tab prvo.")
    else:
        # top agenti po broju akcija u sim
        if not sim.agent_panel.empty:
            counts = sim.agent_panel.groupby("client_id").size().sort_values(ascending=False).head(15)
            st.markdown("**Top 15 najaktivnijih agenata u simulaciji** (broj evenata kroz sve runove):")
            cl_choice = st.selectbox("Klijent", counts.index.tolist())
            sub = sim.agent_panel[sim.agent_panel["client_id"] == cl_choice]
            arch = sub["archetype"].iloc[0] if len(sub) else "?"
            st.markdown(f"**Arhetip:** {arch}")
            ts = sub.groupby(["run", "month"]).size().reset_index(name="actions_in_month")
            fig = px.scatter(
                ts, x=ts["month"].dt.to_timestamp(), y="actions_in_month", color="run",
                height=300, color_continuous_scale="Viridis",
            )
            fig.update_layout(template="plotly_dark", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Nema evenata u trenutnom run-u.")


# ─── Macro tab ─────────────────────────────────────────────────
with tab_macro:
    st.subheader("DZS makro varijable (sintetske, oblik kalibriran na realnost)")
    fig = make_subplots(rows=4, cols=2, subplot_titles=list(macro.columns))
    for i, col in enumerate(macro.columns):
        r, c = (i // 2) + 1, (i % 2) + 1
        fig.add_trace(go.Scatter(
            x=macro.index.to_timestamp(), y=macro[col], mode="lines",
            line=dict(width=2), showlegend=False, name=col,
        ), row=r, col=c)
    fig.update_layout(template="plotly_dark", height=720, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "💡 Stvarni DZS CSV se moze ubaciti u `data/dzs/` s formatom "
        "`month,value` — automatski ce zamijeniti sinteticki niz."
    )


# ─── Backtest tab ──────────────────────────────────────────────
with tab_backtest:
    st.subheader("Backtest — kako bi simulator predvidio 2025-2026 da je treniran na <= 2024-12?")
    with st.spinner("Backtest u tijeku..."):
        rep = run_backtest_cached(DEFAULT_CUTOFF, n_runs=50, horizon=17)

    col1, col2 = st.columns(2)
    col1.metric("MAPE (P50)", f"{rep.mape_p50*100:.1f}%")
    col2.metric("Coverage P10-P90", f"{rep.coverage_p10_p90*100:.1f}%")

    comp = rep.comparison.copy()
    comp["month_ts"] = comp.index.to_timestamp()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=comp["month_ts"], y=comp["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=comp["month_ts"], y=comp["p10"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(34,197,94,0.15)", name="P10-P90"))
    fig.add_trace(go.Scatter(x=comp["month_ts"], y=comp["p50"], mode="lines",
                             line=dict(color="#22c55e", width=2.5), name="P50 (simulator)"))
    fig.add_trace(go.Scatter(x=comp["month_ts"], y=comp["actual"], mode="lines+markers",
                             line=dict(color="#ef4444", width=2.5),
                             marker=dict(size=8), name="Stvarno"))
    fig.update_layout(template="plotly_dark", height=420, margin=dict(l=10, r=10, t=20, b=10),
                      yaxis_title="Novi ugovori / mj")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(comp[["actual", "p10", "p50", "p90", "mean"]].round(1), width="stretch")
    st.caption(
        "💡 Simulator je dizajniran za **scenario usporedbu**, ne preciznu prognozu. "
        "Stvarni mjesecni podaci su iznimno volatilni (10→97→30). Prosjeci P50 odstupaju "
        "~10-15% od stvarnog prosjeka — dovoljno za what-if analizu."
    )
