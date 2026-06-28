"""Povlaci real DZS/Eurostat podatke i sprema u data/dzs/{indicator}.csv.

Primarni izvor: Eurostat SDMX REST (stabilan, JSON-stat format).
Format outputa: CSV s kolonama month,value gdje je month=YYYY-MM.

Run: `python -m digital_twin.dzs_fetcher`
"""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Iterable

import requests
import pandas as pd
import numpy as np

from .config import DZS_DIR


EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data"
HEADERS = {"Accept": "application/json", "User-Agent": "viator-digital-twin/0.1"}

# Per indikator: lista (dataset_code, sdmx_key, opis).
# Dimenzije ovise o datasetu, kljucevi konstruirani prema metadata strukturi.
INDICATOR_SOURCES: dict[str, list[tuple[str, str, str]]] = {
    "cci": [
        # ei_bsco_m: freq.indic.s_adj.unit.geo
        ("ei_bsco_m", "M.BS-CSMCI.SA.BAL.HR",
         "Consumer Confidence Indicator (DG ECFIN, SA)"),
        ("ei_bsco_m", "M.BS-CSMCI.NSA.BAL.HR",
         "CCI NSA fallback"),
    ],
    "retail": [
        # sts_trtu_m: freq.indic_bt.nace_r2.s_adj.unit.geo
        ("sts_trtu_m", "M.VOL_SLS.G47.SCA.I21.HR",
         "Retail trade volume (G47), SCA, base 2021"),
        ("sts_trtu_m", "M.NETTUR.G47.SCA.I21.HR",
         "Retail trade net turnover fallback"),
        ("sts_trtu_m", "M.VOL_SLS.G47.SCA.I15.HR",
         "Retail trade volume base 2015 fallback"),
    ],
    "industry": [
        # sts_inpr_m: freq.indic_bt.nace_r2.s_adj.unit.geo
        ("sts_inpr_m", "M.PROD.B-D.SCA.I21.HR",
         "Industrial production (B-D), SCA, base 2021"),
        ("sts_inpr_m", "M.PRD.B-D.SCA.I21.HR",
         "Industrial production alt key"),
    ],
    "unemp": [
        # une_rt_m: freq.s_adj.age.unit.sex.geo
        ("une_rt_m", "M.SA.TOTAL.PC_ACT.T.HR",
         "Unemployment rate SA, total, %"),
    ],
    "cpi": [
        # prc_hicp_manr: freq.unit.coicop.geo
        ("prc_hicp_manr", "M.RCH_A.CP00.HR",
         "HICP annual rate of change"),
    ],
    "tourism": [
        # tour_occ_nim: freq.c_resid.unit.nace_r2.geo
        ("tour_occ_nim", "M.TOTAL.NR.I551-I553.HR",
         "Nights all residents (DOM+FOR), accommodation total"),
        ("tour_occ_nim", "M.TOTAL.NR.I551.HR",
         "Nights at hotels fallback"),
    ],
}

# Godisnji indikator (interpolira se na mjesecno)
ANNUAL_SOURCES: dict[str, list[tuple[str, str, str]]] = {
    "new_reg": [
        # road_eqr_carpda: nove registracije osobnih po vrsti goriva (godisnje)
        # freq.unit.mot_nrg.geo
        ("road_eqr_carpda", "A.NR.TOTAL.HR",
         "Annual new passenger car registrations (Eurostat)"),
        # road_eqs_carmot: stock (proxy fallback)
        ("road_eqs_carmot", "A.NR.TOTAL.TOTAL.HR",
         "Stock of passenger cars in use (proxy)"),
    ],
}


def fetch_eurostat_json(dataset: str, key: str, start: str = "2019",
                        end: str | None = None) -> dict:
    """Povuci sirovi JSON-stat odgovor s Eurostata."""
    params = {"format": "JSON", "startPeriod": start}
    if end:
        params["endPeriod"] = end
    url = f"{EUROSTAT_BASE}/{dataset}/{key}/"
    resp = requests.get(url, params=params, headers=HEADERS, timeout=45)
    resp.raise_for_status()
    return resp.json()


def parse_jsonstat_to_series(data: dict, value_label: str = "value") -> pd.Series:
    """SDMX JSON-stat -> pandas Series indeksirana s Period('M').

    SDMX JSON ima:
      data['dimension']['time']['category']['index'] = {'2019-01': 0, ...}
      data['value'] = {0: 0.6, 1: 0.8, ...}  (indeks → vrijednost)

    NAPOMENA: za multidim. serije, 'value' indeks je multidim. — koristimo
    samo time os jer smo specificirali fiksne ostale dimenzije u sdmx key-u.
    """
    if "value" not in data or not data["value"]:
        raise ValueError("Empty values returned")

    time_dim = data.get("dimension", {}).get("time", {}).get("category", {}).get("index", {})
    if not time_dim:
        raise ValueError("Missing time dimension in JSON-stat")

    # invert: idx -> time
    idx_to_time = {int(v): k for k, v in time_dim.items()}

    values_dict = data["value"]
    series_dict = {}
    for k, v in values_dict.items():
        idx = int(k)
        if idx in idx_to_time:
            series_dict[idx_to_time[idx]] = float(v)

    if not series_dict:
        raise ValueError("Time index could not be aligned with values")

    s = pd.Series(series_dict, name=value_label)
    # konvertiraj index u Period
    try:
        s.index = pd.PeriodIndex(s.index, freq="M")
    except Exception:
        # neki datasetovi vracaju "2024" za godisnje
        s.index = pd.PeriodIndex(s.index, freq="A")
    return s.sort_index()


def _save_csv(series: pd.Series, name: str) -> Path:
    DZS_DIR.mkdir(parents=True, exist_ok=True)
    path = DZS_DIR / f"{name}.csv"
    df = series.reset_index().rename(columns={"index": "month", 0: "value"})
    df.columns = ["month", "value"]
    df["month"] = df["month"].astype(str)
    df.to_csv(path, index=False)
    return path


def _annual_to_monthly(annual: pd.Series, freq: str = "M") -> pd.Series:
    """Linearna interpolacija godisnjih vrijednosti na mjesecne (sredina godine)."""
    if annual.index.freqstr != "A-DEC":
        try:
            annual.index = pd.PeriodIndex(annual.index, freq="A")
        except Exception:
            pass
    # mapiraj na sredinu godine (jul = 7)
    annual_ts = annual.copy()
    annual_ts.index = pd.PeriodIndex(
        [pd.Period(f"{p.year}-07", freq="M") for p in annual.index], freq="M"
    )
    full = pd.period_range(
        pd.Period(f"{annual.index.min().year}-01", freq="M"),
        pd.Period(f"{annual.index.max().year}-12", freq="M"),
        freq="M",
    )
    s = annual_ts.reindex(full).interpolate(method="linear", limit_direction="both")
    return s


def fetch_indicator(name: str, sources: Iterable[tuple[str, str, str]],
                    start: str = "2019", min_rows: int = 10) -> pd.Series | None:
    """Pokusaj redom sources; vrati prvu uspjesnu seriju."""
    for dataset, key, desc in sources:
        try:
            print(f"   pokušaj: {dataset} / {key}")
            data = fetch_eurostat_json(dataset, key, start=start)
            s = parse_jsonstat_to_series(data, value_label=name)
            if len(s) < min_rows:
                print(f"     -> premalo podataka ({len(s)} redaka, treba {min_rows}+), probaj sljedeci...")
                continue
            print(f"     ✓ {desc} | n={len(s)}, range {s.index.min()} -> {s.index.max()}")
            return s
        except requests.HTTPError as e:
            print(f"     ✗ HTTP {e.response.status_code}: {e.response.text[:120]}")
        except Exception as e:
            print(f"     ✗ {type(e).__name__}: {e}")
        time.sleep(0.5)
    return None


def fetch_all() -> dict[str, dict]:
    """Glavna metoda — povlaci sve indikatore i sprema CSV-ove."""
    report = {}

    # 1) Mjesecni indikatori
    for name, sources in INDICATOR_SOURCES.items():
        print(f"\n=== {name} ===")
        s = fetch_indicator(name, sources)
        if s is not None:
            p = _save_csv(s, name)
            report[name] = {
                "status": "ok", "rows": len(s),
                "first": str(s.index.min()), "last": str(s.index.max()),
                "path": str(p),
            }
        else:
            report[name] = {"status": "FAIL"}

    # 2) Godisnji -> mjesecni (vise povijesti, manji min_rows)
    for name, sources in ANNUAL_SOURCES.items():
        print(f"\n=== {name} (godisnji -> mj interpolacija) ===")
        s = fetch_indicator(name, sources, start="2013", min_rows=4)
        if s is not None:
            sm = _annual_to_monthly(s)
            # samo trazeno razdoblje (od 2019)
            sm = sm[sm.index >= pd.Period("2019-01", freq="M")]
            p = _save_csv(sm, name)
            report[name] = {
                "status": "ok (interpolated)", "rows": len(sm),
                "first": str(sm.index.min()), "last": str(sm.index.max()),
                "path": str(p),
            }
        else:
            report[name] = {"status": "FAIL"}

    return report


if __name__ == "__main__":
    print("Eurostat SDMX REST → data/dzs/")
    print(f"Output: {DZS_DIR}")
    rep = fetch_all()

    print("\n" + "=" * 60)
    print("REZULTAT:")
    print("=" * 60)
    for name, info in rep.items():
        s = info.get("status", "?")
        if s == "ok" or s.startswith("ok"):
            print(f"  ✓ {name:10s} | {info['rows']:4d} mj | "
                  f"{info['first']} -> {info['last']}")
        else:
            print(f"  ✗ {name:10s} | FAIL")
