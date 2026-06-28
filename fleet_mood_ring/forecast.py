"""Faza 6 — Forecast indeksa za sljedeca N mjeseci.

SARIMAX (season=12) s gracioznim fallbackom na rolling extrapolation
ako je premalo podataka ili model ne konvergira.
"""
from __future__ import annotations
import warnings
import pandas as pd
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from statsmodels.tsa.statespace.sarimax import SARIMAX


def _to_timestamp_index(s: pd.Series) -> pd.Series:
    out = s.copy()
    if hasattr(out.index, "to_timestamp"):
        out.index = out.index.to_timestamp()
    return out


def forecast_index(series: pd.Series, n_periods: int = 3) -> pd.DataFrame:
    """Vrati DataFrame s kolonama: mean, lower_95, upper_95.

    Indeksiran po Period (M) za buduce mjesece.
    """
    s = series.dropna()
    if len(s) < 12:
        return _fallback_forecast(s, n_periods)

    ts = _to_timestamp_index(s)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                ts,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False, maxiter=200)
            fc = fit.get_forecast(steps=n_periods)
            mean = fc.predicted_mean
            ci = fc.conf_int(alpha=0.05)
    except Exception:
        return _fallback_forecast(s, n_periods)

    # clip u 0-100 raspon
    mean = mean.clip(0, 100)
    lower = ci.iloc[:, 0].clip(0, 100)
    upper = ci.iloc[:, 1].clip(0, 100)

    # natrag u Period index
    idx = pd.period_range(
        start=s.index.max() + 1, periods=n_periods, freq="M"
    )
    return pd.DataFrame({
        "mean": mean.values,
        "lower_95": lower.values,
        "upper_95": upper.values,
    }, index=idx)


def _fallback_forecast(s: pd.Series, n_periods: int) -> pd.DataFrame:
    """Jednostavan fallback: zadrzi zadnju vrijednost s sirim CI."""
    if len(s) == 0:
        idx = pd.period_range(start=pd.Period("2026-01", freq="M"), periods=n_periods, freq="M")
        return pd.DataFrame(
            {"mean": [50.0] * n_periods, "lower_95": [0.0] * n_periods, "upper_95": [100.0] * n_periods},
            index=idx,
        )
    last_val = s.iloc[-1]
    sd = s.std() or 10.0
    idx = pd.period_range(start=s.index.max() + 1, periods=n_periods, freq="M")
    return pd.DataFrame({
        "mean": [last_val] * n_periods,
        "lower_95": np.clip([last_val - 1.96 * sd] * n_periods, 0, 100),
        "upper_95": np.clip([last_val + 1.96 * sd] * n_periods, 0, 100),
    }, index=idx)


def forecast_all_indices(indices: pd.DataFrame, n_periods: int = 3) -> dict[str, pd.DataFrame]:
    """Vrati dict {index_name: forecast_df}."""
    out = {}
    for name in ["CMI", "EAI", "DHI"]:
        if name in indices.columns:
            out[name] = forecast_index(indices[name], n_periods=n_periods)
    return out


if __name__ == "__main__":
    from .data_prep import prepare
    from .signals import compute_monthly_signals
    from .indices import compute_indices

    df = prepare()
    sig = compute_monthly_signals(df)
    idx = compute_indices(sig)

    print("Forecast 3 mjeseca naprijed:")
    for name in ["CMI", "EAI", "DHI"]:
        fc = forecast_index(idx[name], n_periods=3)
        print(f"\n  {name}:")
        print(fc.round(1).to_string())
