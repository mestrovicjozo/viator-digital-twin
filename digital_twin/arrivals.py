"""Faza 3 — Model dolazaka novih klijenata.

Treniraj Poisson GLM: new_clients_per_month ~ makro_features.
Svaki novi klijent dobiva arhetip iz marginalne distribucije nedavno
pristiglih klijenata (zadnja 24 mjeseca).
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import MACRO_INDICATORS, DEFAULT_SEED


@dataclass
class ArrivalModel:
    glm_result: object                     # statsmodels GLMResults
    archetype_marginal: dict[str, float]    # arhetip -> P(novi klijent = arhetip)
    macro_cols: list[str]
    base_month: pd.Period                   # mjesec t=0 (referentni)
    macro_mu: np.ndarray                    # za standardizaciju
    macro_sd: np.ndarray
    historical_max: float                   # max povijesnih arrivala (cap)
    nb_dispersion: float = 0.0              # NB disperzija alpha (var = mu + alpha*mu^2)
    _latest_t: float = 0.0                  # zadnji t indeks za default

    def t_for_month(self, month: pd.Period) -> float:
        return float((month - self.base_month).n)

    def __post_init__(self):
        pass

    def expected_rate(self, macro_row: pd.Series, t_index: float = None) -> float:
        if t_index is None:
            t_index = self._latest_t
        macro_vals = macro_row[self.macro_cols].fillna(0).values
        macro_z = (macro_vals - self.macro_mu) / self.macro_sd
        x = np.concatenate([[1.0, t_index], macro_z])
        eta = self.glm_result.params @ x
        return float(np.exp(eta))

    def sample_arrivals(
        self, macro_row: pd.Series, rng: np.random.Generator,
        t_index: float = None,
    ) -> list[str]:
        """Vrati listu arhetipova novih klijenata u ovom mjesecu."""
        lam = max(self.expected_rate(macro_row, t_index=t_index), 0.01)
        # tvrdi cap: ne vise od 3x povijesnog max-a (sanity, olabavljen da
        # dopusti realne skokove koje vidimo u podacima)
        lam = min(lam, 3.0 * max(self.historical_max, 5.0))
        # Negativna binomna umjesto cistog Poissona: stvarni dolasci su
        # overdispergirani (var >> mean), pa NB daje realniji raspon (siri P10-P90).
        if self.nb_dispersion > 1e-6:
            n_param = 1.0 / self.nb_dispersion
            p_param = n_param / (n_param + lam)
            n = int(rng.negative_binomial(n_param, p_param))
        else:
            n = int(rng.poisson(lam))
        if n == 0:
            return []
        names = list(self.archetype_marginal.keys())
        probs = np.array([self.archetype_marginal[k] for k in names])
        probs = probs / probs.sum()
        return list(rng.choice(names, size=n, p=probs))


def fit_arrival_model(
    df: pd.DataFrame,
    archetypes: pd.DataFrame,
    macro: pd.DataFrame,
    cutoff: pd.Period | None = None,
    recent_months_for_marginal: int = 24,
    seed: int = DEFAULT_SEED,
) -> ArrivalModel:
    """Naci broj novih klijenata po mjesecu, fit Poisson GLM s makro inputima."""
    work = df.copy()
    work["activation_month"] = work["activation"].dt.to_period("M")
    if cutoff is not None:
        work = work[work["activation_month"] <= cutoff]

    # prvi ugovor po klijentu = njegov "dolazak"
    first = work.sort_values("activation").groupby("client").first().reset_index()
    arrivals = first.groupby("activation_month").size().rename("n_new")

    # poravnaj na sve mjesece i spoji s makro
    obs_end = cutoff if cutoff is not None else work["activation_month"].max()
    all_months = pd.period_range(arrivals.index.min(), obs_end, freq="M")
    arrivals = arrivals.reindex(all_months, fill_value=0)

    macro_aligned = macro.reindex(all_months).ffill().bfill()

    y = arrivals.values.astype(float)
    base_month = all_months[0]
    t_index = np.array([(m - base_month).n for m in all_months], dtype=float)
    # standardiziraj makro da koeficijenti budu usporedivi i regularizacija jednolika
    macro_vals = macro_aligned[MACRO_INDICATORS].fillna(0).values
    macro_mu = macro_vals.mean(axis=0)
    macro_sd = macro_vals.std(axis=0) + 1e-9
    macro_z = (macro_vals - macro_mu) / macro_sd
    X = np.column_stack([
        np.ones_like(t_index),
        t_index,
        macro_z,
    ])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sm.GLM(y, X, family=sm.families.Poisson())
        # L2 regularizacija SAMO na makro koeficijente (sprjecava eksploziju kad
        # realni makro ima monotone trendove). Intercept i t_index (stvarni rast)
        # se NE kaznjavaju — inace model spljosti rast i sustavno podcjenjuje.
        n_params = X.shape[1]
        alpha_vec = np.full(n_params, 0.5)
        alpha_vec[0] = 0.0   # intercept (slobodan)
        alpha_vec[1] = 0.2   # t_index: blaga kazna da trend ne extrapolira prestrmo
        try:
            result = glm.fit_regularized(alpha=alpha_vec, L1_wt=0.0)
        except Exception:
            result = glm.fit()

    # Procijeni overdispersiju (NB alpha) iz Pearsonovih reziduala:
    # var = mu + alpha*mu^2  =>  alpha = mean( ((y-mu)^2 - mu) / mu^2 )
    try:
        mu = np.clip(result.predict(X), 1e-6, None)
        disp = (((y - mu) ** 2 - mu) / (mu ** 2))
        nb_alpha = float(np.clip(np.nanmean(disp), 0.0, 10.0))
    except Exception:
        nb_alpha = 0.0

    # marginalna distribucija arhetipova kod nedavno pristiglih klijenata
    cutoff_ts = obs_end.to_timestamp(how="end")
    recent_first = first[first["activation_month"] >= (obs_end - recent_months_for_marginal)]
    recent_archetypes = archetypes.loc[
        archetypes.index.intersection(recent_first["client"])
    ]["archetype"]
    counts = recent_archetypes.value_counts()
    if counts.empty:
        # fallback: cijela populacija
        counts = archetypes["archetype"].value_counts()
    probs = (counts / counts.sum()).to_dict()

    return ArrivalModel(
        glm_result=result,
        archetype_marginal=probs,
        macro_cols=MACRO_INDICATORS,
        base_month=base_month,
        macro_mu=macro_mu, macro_sd=macro_sd,
        historical_max=float(y.max()),
        nb_dispersion=nb_alpha,
        _latest_t=float(t_index[-1]),
    )


if __name__ == "__main__":
    from .data_loader import load_enriched_contracts
    from .archetypes import fit_archetypes
    from .macro import load_macro
    from .config import DEFAULT_CUTOFF

    df = load_enriched_contracts()
    cutoff = pd.Period(DEFAULT_CUTOFF, freq="M")
    _, feats = fit_archetypes(df, cutoff=cutoff)
    macro = load_macro()

    am = fit_arrival_model(df, feats[["archetype"]], macro, cutoff=cutoff)

    print("GLM koeficijenti (Poisson, log link):")
    coefs = am.glm_result.params
    names = ["const", "t_index"] + MACRO_INDICATORS
    for n, c in zip(names, coefs):
        print(f"  {n:10s} {c:+.4f}")
    print()

    print("Marginalna distribucija arhetipova (novi klijenti):")
    for a, p in sorted(am.archetype_marginal.items(), key=lambda x: -x[1]):
        print(f"  {a:30s} {p:.2%}")
    print()

    print("Sample (5 mjeseci):")
    rng = np.random.default_rng(42)
    test_months = ["2025-01", "2025-07", "2026-01", "2026-04", "2026-12"]
    for m in test_months:
        mp = pd.Period(m, freq="M")
        row = macro.loc[mp]
        t = am.t_for_month(mp)
        lam = am.expected_rate(row, t_index=t)
        sample = am.sample_arrivals(row, rng, t_index=t)
        print(f"  {m}: lambda={lam:.2f}, sampled={len(sample)}")
