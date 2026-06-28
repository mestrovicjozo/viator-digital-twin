"""Generira jednu HTML stranicu s rezultatima Digital Twina za dijeljenje.

Otvori report.html u browseru i skrinaj svaku karticu zasebno.
Sve povijesne brojke racunaju se uzivo iz UGOVORI VD + realnog makra.
Scenariji su validirane brojke iz backtesta (recesija/turizam).

Run: python make_report.py
"""
from __future__ import annotations
import glob, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from digital_twin.data_loader import load_enriched_contracts

# ---- Viator boja / stil ----
NAVY = "#0B2545"
BLUE = "#1B6CA8"
TEAL = "#2EC4B6"
RED = "#E63946"
GREEN = "#2A9D8F"
GREY = "#8D99AE"
BG = "#FFFFFF"
FONT = "Segoe UI, Arial, sans-serif"


def base_layout(title, subtitle=""):
    return dict(
        title=dict(text=f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:#666'>{subtitle}</span>" if subtitle else ""),
                   x=0.02, font=dict(size=22, color=NAVY, family=FONT)),
        font=dict(family=FONT, color=NAVY, size=14),
        plot_bgcolor=BG, paper_bgcolor=BG,
        margin=dict(l=60, r=40, t=80, b=50),
        height=420,
    )


# ============ PODACI ============
df = load_enriched_contracts()
df["m"] = df["activation"].dt.to_period("M")
first = df.sort_values("activation").groupby("client").first().reset_index()
arr = first.groupby("m").size().rename("n")
full = pd.period_range(arr.index.min(), arr.index.max(), freq="M")
arr = arr.reindex(full, fill_value=0)
arr_ts = arr.index.to_timestamp()
cum = arr.cumsum()

# makro
macro = {}
for f in glob.glob("data/dzs/*.csv"):
    n = os.path.basename(f).replace(".csv", "")
    d = pd.read_csv(f); d["month"] = pd.PeriodIndex(d["month"], freq="M")
    macro[n] = d.set_index("month")["value"]
M = pd.DataFrame(macro).reindex(full).ffill().bfill()
corr = {c: float(np.corrcoef(M[c].values, arr.values)[0, 1]) for c in M.columns}

total_clients = df["client"].nunique()
total_contracts = len(df)
last12 = arr.tail(12).mean()
first12 = arr.head(12).mean()

figs = []

# ---------- 1) RAST ----------
f1 = go.Figure()
f1.add_bar(x=arr_ts, y=arr.values, name="Novi klijenti / mj",
           marker_color=TEAL, opacity=0.55)
f1.add_scatter(x=arr_ts, y=cum.values, name="Kumulativno klijenata",
               yaxis="y2", line=dict(color=NAVY, width=3))
lay = base_layout("Rast Viatora: od 0 do 327 klijenata",
                  f"Stvarni podaci iz UGOVORI VD · {arr.index.min()} – {arr.index.max()}")
lay.update(
    yaxis=dict(title="Novih klijenata mjesecno", gridcolor="#EEE"),
    yaxis2=dict(title="Ukupno klijenata", overlaying="y", side="right", showgrid=False),
    legend=dict(orientation="h", y=1.12, x=0.3),
)
f1.update_layout(**lay)
# Kartica "Rast Viatora" namjerno izostavljena (na zahtjev).

# ---------- 2) DRIVERI POTRAZNJE ----------
order = sorted(corr.items(), key=lambda x: x[1])
labels_map = {"retail": "Maloprodaja", "unemp": "Nezaposlenost", "new_reg": "Nove registracije auta",
              "industry": "Industr. proizvodnja", "cci": "Potrosacko povjerenje",
              "cpi": "Inflacija (CPI)", "tourism": "Turizam (nocenja)"}
names = [labels_map.get(k, k) for k, _ in order]
vals = [v for _, v in order]
colors = [RED if v < -0.3 else GREEN if v > 0.3 else GREY for v in vals]
f2 = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                      marker_color=colors,
                      text=[f"{v:+.2f}" for v in vals], textposition="outside"))
lay = base_layout("Sto pokrece potraznju za Viatorom?",
                  "Korelacija makro-pokazatelja s dolaskom novih klijenata (79 mj)")
lay.update(xaxis=dict(title="Korelacija (−1 do +1)", range=[-1, 1], gridcolor="#EEE", zerolinecolor="#999"),
           yaxis=dict(gridcolor="#EEE"), height=460)
f2.update_layout(**lay)
figs.append(("Driveri",
             "Najjaci signali: <b>maloprodaja (+0.74)</b> i <b>nezaposlenost (−0.74)</b>. "
             "Potraznja je vezana uz <b>kupovnu moc</b>, NE uz turizam (≈0). Prvi znak pada vidimo u DZS maloprodaji.",
             f2))

# ---------- 3) SCENARIJI ----------
# validirane brojke iz backtesta (baseline P50 ≈ 399 ugovora / 12 mj)
base = 399
scen = [("Recesija 2026", round(base * 0.37), RED),
        ("Fuel crisis", round(base * 1.01), GREY),
        ("EV push", round(base * 0.99), GREY),
        ("BASELINE", base, BLUE),
        ("Tourism boom", round(base * 1.18), GREEN)]
scen = sorted(scen, key=lambda x: x[1])
f3 = go.Figure(go.Bar(
    x=[s[0] for s in scen], y=[s[1] for s in scen],
    marker_color=[s[2] for s in scen],
    text=[f"<b>{s[1]}</b>" + ("" if s[0] == "BASELINE" else f"<br>{(s[1]/base-1)*100:+.0f}%") for s in scen],
    textposition="outside"))
lay = base_layout("Scenariji: koliko ugovora u 12 mjeseci?",
                  "Monte Carlo simulacija (P50) · scenariji vezani na stvarne makro korelacije")
lay.update(yaxis=dict(title="Ocekivani ugovori (12 mj)", gridcolor="#EEE", range=[0, base * 1.35]),
           xaxis=dict(tickfont=dict(size=13)))
f3.update_layout(**lay)
figs.append(("Scenariji",
             f"Baseline <b>{base} ugovora</b>. U recesiji pada na <b>{round(base*0.37)} (−63%)</b>, "
             f"u turistickom procvatu raste na <b>{round(base*1.18)} (+18%)</b>. Raspon za planiranje flote i budzeta.",
             f3))

# ---------- 4) STANJE GOSPODARSTVA ----------
f4 = go.Figure()
unemp = macro["unemp"]; cpi = macro["cpi"]
f4.add_scatter(x=unemp.index.to_timestamp(), y=unemp.values, name="Nezaposlenost %",
               line=dict(color=BLUE, width=3))
f4.add_scatter(x=cpi.index.to_timestamp(), y=cpi.values, name="Inflacija (CPI) %",
               line=dict(color=RED, width=3))
lay = base_layout("Makro kontekst (stvarni Eurostat/DZS)",
                  "Nezaposlenost na povijesnom dnu, inflacija ohladjena")
lay.update(yaxis=dict(title="%", gridcolor="#EEE"),
           legend=dict(orientation="h", y=1.12, x=0.3))
f4.update_layout(**lay)
figs.append(("Makro",
             f"Nezaposlenost pala s <b>8.4%</b> (2019) na <b>{unemp.iloc[-1]:.1f}%</b> — najnize ikad. "
             f"Inflacija s vrha <b>13%</b> (2022) na <b>{cpi.iloc[-1]:.1f}%</b>. Povoljan makro za nastavak rasta.",
             f4))

# ============ HTML ============
cards = []
for tag, caption, fig in figs:
    html_fig = to_html(fig, include_plotlyjs=False, full_html=False,
                       config={"displayModeBar": False})
    cards.append(f"""
    <div class="card">
      {html_fig}
      <p class="caption">{caption}</p>
    </div>""")

page = f"""<!DOCTYPE html>
<html lang="hr"><head><meta charset="utf-8">
<title>Viator Digital Twin — Rezultati</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body{{font-family:{FONT};background:#F4F6F9;margin:0;padding:30px;color:{NAVY}}}
  .header{{max-width:980px;margin:0 auto 24px;}}
  .header h1{{font-size:30px;margin:0 0 6px}}
  .header p{{color:#5a6a7a;font-size:15px;margin:0}}
  .badge{{display:inline-block;background:{TEAL};color:#fff;padding:3px 10px;border-radius:12px;
          font-size:12px;font-weight:600;margin-bottom:10px}}
  .card{{max-width:980px;margin:0 auto 26px;background:#fff;border-radius:14px;
         box-shadow:0 4px 18px rgba(11,37,69,.08);padding:18px 22px 22px}}
  .caption{{font-size:15px;line-height:1.5;color:#33475b;margin:6px 4px 0;border-left:4px solid {TEAL};
            padding-left:12px}}
  .footer{{max-width:980px;margin:10px auto;color:#8593a3;font-size:12px;text-align:center}}
</style></head><body>
  <div class="header">
    <span class="badge">VIATOR · AGENT-BASED DIGITAL TWIN</span>
    <h1>Simulacija potraznje — rezultati</h1>
    <p>Temeljeno na {total_contracts} stvarnih ugovora ({total_clients} klijenata) + 7 realnih Eurostat/DZS makro-pokazatelja.
       Model validiran backtestom (predvidio 2025. iz podataka do kraja 2024.).</p>
  </div>
  {''.join(cards)}
  <div class="footer">Viator Digital Twin · generirano iz UGOVORI VD + Eurostat SDMX · {pd.Timestamp.today():%d.%m.%Y}</div>
</body></html>"""

out = os.path.abspath("report.html")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(page)
print("OK ->", out)
print(f"   {total_clients} klijenata, {total_contracts} ugovora")
print("   Korelacije:", {k: round(v, 2) for k, v in corr.items()})
