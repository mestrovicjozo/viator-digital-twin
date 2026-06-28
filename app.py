"""Streamlit dashboard — Fleet Mood Ring / Viator Indeks."""
from __future__ import annotations

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fleet_mood_ring.data_prep import prepare
from fleet_mood_ring.signals import compute_monthly_signals, compute_segment_breakdown, SIGNAL_DEFS
from fleet_mood_ring.indices import compute_indices, index_drivers, INDEX_DESCRIPTIONS
from fleet_mood_ring.validation import (
    decompose_index, detect_anomalies, known_events_in_range,
)
from fleet_mood_ring.forecast import forecast_all_indices
from fleet_mood_ring.narrative import explain_month, headline


# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Viator Indeks — Fleet Mood Ring",
    page_icon="🌡️",
    layout="wide",
)

INDEX_COLORS = {
    "CMI": "#22c55e",  # zelena
    "EAI": "#ef4444",  # crvena
    "DHI": "#f59e0b",  # narancasta
}


def _hex_to_rgb(h: str) -> str:
    """Pretvori #RRGGBB u 'r,g,b' za rgba()."""
    h = h.lstrip("#")
    return f"{int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)}"


# ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_all():
    df = prepare()
    by_segment = compute_segment_breakdown(df)
    indices_by_segment = {
        seg: compute_indices(sig) for seg, sig in by_segment.items()
    }
    return df, by_segment, indices_by_segment


df_raw, signals_by_seg, indices_by_seg = load_all()


# ─────────────────────────────────────────────────────────────────
# Sidebar
st.sidebar.title("🌡️ Viator Indeks")
st.sidebar.markdown("**Fleet Mood Ring** — kolektivno raspolozenje, ekonomski oprez i potraznja iz vlastitih ugovornih podataka.")
st.sidebar.markdown("---")

segment = st.sidebar.selectbox(
    "Segment vozila",
    options=["all", "standard", "premium", "commercial"],
    format_func=lambda s: {
        "all": "Sve",
        "standard": "Standard",
        "premium": "Premium",
        "commercial": "Commercial / utility",
    }[s],
)

show_forecast = st.sidebar.checkbox("Prikazi forecast (3 mj)", value=True)
show_events = st.sidebar.checkbox("Prikazi poznate evente", value=True)
show_decomp = st.sidebar.checkbox("Sezonska dekompozicija", value=False)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Pokrivenost podataka:** {len(df_raw)} ugovora, "
    f"{df_raw['client'].nunique()} klijenata, "
    f"{df_raw['activation'].min():%Y-%m} → {df_raw['activation'].max():%Y-%m}."
)


signals = signals_by_seg[segment]
indices = indices_by_seg[segment]

if indices.empty or indices["CMI"].dropna().empty:
    st.warning("Za odabrani segment nema dovoljno podataka za izracun indeksa.")
    st.stop()


# ─────────────────────────────────────────────────────────────────
# HEADER
st.title("Viator Indeks")
st.markdown(
    "Tri kompozitna indeksa izvedena iskljucivo iz **ugovornih podataka** — "
    "bez anketa, bez vanjskih izvora. Mjeri ono sto klijenti **rade**, a ne sto **kazu**."
)

latest_month = indices.dropna(subset=["CMI"]).index.max()
prev_month = latest_month - 1 if (latest_month - 1) in indices.index else None

st.info(headline(indices, latest_month))


# ─────────────────────────────────────────────────────────────────
# HERO — 3 gauges
def gauge(value: float, delta: float | None, title: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta" if delta is not None else "gauge+number",
        value=value,
        delta={"reference": value - delta, "increasing": {"color": "green"}, "decreasing": {"color": "red"}} if delta is not None else None,
        title={"text": title, "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.3},
            "steps": [
                {"range": [0, 30], "color": "#1f2937"},
                {"range": [30, 70], "color": "#374151"},
                {"range": [70, 100], "color": "#4b5563"},
            ],
            "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.8, "value": 50},
        },
        number={"suffix": "/100", "font": {"size": 32}},
    ))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
    return fig


cols = st.columns(3)
for col, name in zip(cols, ["CMI", "EAI", "DHI"]):
    val = indices.loc[latest_month, name]
    delta = (val - indices.loc[prev_month, name]) if prev_month is not None and not pd.isna(indices.loc[prev_month, name]) else None
    with col:
        st.plotly_chart(gauge(val, delta, name, INDEX_COLORS[name]), width="stretch")
        st.caption(INDEX_DESCRIPTIONS[name])


# ─────────────────────────────────────────────────────────────────
# TIME SERIES
st.markdown("## Indeksi kroz vrijeme")

forecasts = forecast_all_indices(indices, n_periods=3) if show_forecast else {}

fig = go.Figure()
for name in ["CMI", "EAI", "DHI"]:
    s = indices[name].dropna()
    x_dates = s.index.to_timestamp()
    fig.add_trace(go.Scatter(
        x=x_dates, y=s.values, mode="lines+markers",
        name=name, line=dict(color=INDEX_COLORS[name], width=2.5),
        marker=dict(size=6),
    ))
    # anomalije
    an = detect_anomalies(indices[name])
    if not an.empty:
        an_ts = pd.PeriodIndex(an["month"], freq="M").to_timestamp()
        fig.add_trace(go.Scatter(
            x=an_ts, y=an["value"], mode="markers",
            marker=dict(size=14, color=INDEX_COLORS[name], symbol="diamond", line=dict(width=2, color="white")),
            name=f"{name} anomalija",
            showlegend=False,
            hovertemplate=f"<b>{name} anomalija</b><br>%{{x|%Y-%m}}<br>vrijednost: %{{y:.1f}}<extra></extra>",
        ))
    # forecast
    if show_forecast and name in forecasts:
        fc = forecasts[name]
        last_x = s.index.max().to_timestamp()
        last_y = s.iloc[-1]
        fc_x = list(fc.index.to_timestamp())
        fig.add_trace(go.Scatter(
            x=[last_x] + fc_x, y=[last_y] + list(fc["mean"]),
            mode="lines+markers", name=f"{name} forecast",
            line=dict(color=INDEX_COLORS[name], width=2, dash="dot"),
            marker=dict(size=6, symbol="x"),
            showlegend=False,
        ))
        # confidence band
        fig.add_trace(go.Scatter(
            x=fc_x + fc_x[::-1],
            y=list(fc["upper_95"]) + list(fc["lower_95"])[::-1],
            fill="toself", fillcolor=f"rgba({_hex_to_rgb(INDEX_COLORS[name])}, 0.12)",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))

# eventi
if show_events:
    events = known_events_in_range(indices.index.min(), indices.index.max())
    for p, label in events:
        ts = p.to_timestamp()
        fig.add_vline(x=ts, line_width=1, line_dash="dot", line_color="gray", opacity=0.4)
        fig.add_annotation(x=ts, y=100, text=label, showarrow=False, font=dict(size=9, color="gray"), yshift=10)

fig.update_layout(
    height=460,
    template="plotly_dark",
    hovermode="x unified",
    xaxis_title=None, yaxis_title="0-100",
    yaxis=dict(range=[-5, 110]),
    legend=dict(orientation="h", y=-0.15),
    margin=dict(l=10, r=10, t=40, b=10),
)
st.plotly_chart(fig, width="stretch")


# ─────────────────────────────────────────────────────────────────
# DRILL-DOWN
st.markdown("## 🔍 Sto je pomaknulo indeks?")
available_months = list(indices.dropna(subset=["CMI"]).index.sort_values(ascending=False))
month_choices = {str(m): m for m in available_months}
sel_label = st.selectbox(
    "Odaberi mjesec za drill-down",
    options=list(month_choices.keys()),
    index=0,
)
sel_month = month_choices[sel_label]

drill_cols = st.columns(3)
for col, name in zip(drill_cols, ["CMI", "EAI", "DHI"]):
    with col:
        st.markdown(f"### {name}")
        st.markdown(explain_month(signals, indices, sel_month, name))


# ─────────────────────────────────────────────────────────────────
# SEZONSKA DEKOMPOZICIJA
if show_decomp:
    st.markdown("## 📊 Sezonska dekompozicija")
    decomp_index = st.radio("Indeks za dekompoziciju", ["CMI", "EAI", "DHI"], horizontal=True)
    decomp = decompose_index(indices[decomp_index])
    fig_d = make_subplots(rows=4, cols=1, shared_xaxes=True,
                          subplot_titles=("Observed", "Trend", "Seasonal", "Residual"))
    for i, col_name in enumerate(["observed", "trend", "seasonal", "resid"], start=1):
        fig_d.add_trace(go.Scatter(
            x=decomp.index, y=decomp[col_name], mode="lines",
            line=dict(color=INDEX_COLORS[decomp_index], width=1.5),
            showlegend=False,
        ), row=i, col=1)
    fig_d.update_layout(height=520, template="plotly_dark", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_d, width="stretch")


# ─────────────────────────────────────────────────────────────────
# FOOTER — sirovi signali
with st.expander("📋 Sirovi signali (zadnjih 12 mjeseci)"):
    sig_view = signals.tail(12).round(2)
    sig_view.index = sig_view.index.astype(str)
    st.dataframe(sig_view, width="stretch")

    st.markdown("**Definicije signala:**")
    for k, v in SIGNAL_DEFS.items():
        st.markdown(f"- `{k}` — {v}")


with st.expander("ℹ️ O metodologiji"):
    st.markdown("""
**Tok podataka:**
1. **Faza 0** — `UGOVORI VD.xlsx` se ucitava i obogacuje izvedenim stupcima
   (segment, price_tier, model_swap, is_renewal, tier_change…).
2. **Faza 1** — 11 sirovih signala se racunaju po mjesecu, s 3-mjesecnim rolling smoothingom.
3. **Faza 2** — Svaki signal se z-standardizira i ulazi u ponderiranu sumu;
   rezultat se mapira u 0-100 percentilom unutar vlastite povijesti.
4. **Faza 3** — STL dekompozicija (period=12) izdvaja sezonu; anomalije = |z(rezidual)| > 1.5.
5. **Faza 5** — Rule-based narrative na temelju top-3 drivera po doprinosu.
6. **Faza 6** — SARIMAX(1,1,1)(1,0,1,12) forecast 3 mjeseca naprijed.

**Sto NIJE u podacima:** stvarni datumi povrata (0/1153 popunjeno).
Stoga je `early_return_rate` zamijenjen s `activation_delay_days`
i `model_swap_rate` kao ponasajni signali.
    """)


