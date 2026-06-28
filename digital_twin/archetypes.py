"""Faza 1 — Arhetipovi klijenata.

Feature extraction po klijentu, K-means clustering, ljudski citljivi labeli.
"""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from .config import ARCHETYPE_FEATURES, N_ARCHETYPES, DEFAULT_SEED


@dataclass
class ArchetypeModel:
    scaler: StandardScaler
    kmeans: KMeans
    pca: PCA                  # za 2D vizualizaciju
    feature_cols: list[str]
    labels: dict[int, str]    # cluster_id -> human label

    def assign(self, features_df: pd.DataFrame) -> pd.Series:
        X = features_df[self.feature_cols].fillna(0).values
        Xs = self.scaler.transform(X)
        ids = self.kmeans.predict(Xs)
        return pd.Series([self.labels[i] for i in ids], index=features_df.index, name="archetype")


def client_features(df: pd.DataFrame, cutoff: pd.Period | None = None) -> pd.DataFrame:
    """Izvuci feature vektor po klijentu iz povijesti do `cutoff` (ili svega)."""
    work = df.copy()
    if cutoff is not None:
        work = work[work["activation"] <= cutoff.to_timestamp(how="end")]

    g = work.groupby("client")
    feats = pd.DataFrame({
        "total_contracts": g.size(),
        "avg_duration_months": g["duration_months"].mean(),
        "duration_std": g["duration_months"].std().fillna(0),
        "mean_renewal_gap_days": g["renewal_gap_days"].mean(),
        "pct_premium": g["segment"].apply(lambda s: (s == "premium").mean()),
        "pct_standard": g["segment"].apply(lambda s: (s == "standard").mean()),
        "pct_commercial": g["segment"].apply(lambda s: (s == "commercial").mean()),
        "upgrade_rate": g["is_upgrade"].mean(),
        "downgrade_rate": g["is_downgrade"].mean(),
        "model_swap_rate": g["model_swap"].mean(),
        "tenure_months": (g["activation"].max() - g["activation"].min()).dt.days / 30.44,
    })

    # active contracts at cutoff (default: zadnji datum aktivacije)
    cutoff_ts = (
        cutoff.to_timestamp(how="end") if cutoff is not None
        else work["activation"].max()
    )
    active = work.assign(
        still_active=work["end_by_activation"] > cutoff_ts
    ).groupby("client")["still_active"].sum()
    feats["active_contracts"] = active.reindex(feats.index).fillna(0).astype(int)

    feats["avg_monthly_km"] = g["monthly_km"].mean()

    # contracts per year = total / tenure_years
    tenure_years = (feats["tenure_months"] / 12).clip(lower=1 / 12)
    feats["contracts_per_year"] = feats["total_contracts"] / tenure_years

    feats = feats.fillna(0)
    return feats


def _human_label(centroid: pd.Series) -> str:
    """Heuristika koja iz centroida (u original-feature scale) izvodi cilj.

    Prioritet: 1) volumen, 2) commercial mix, 3) premium mix, 4) trajanje, 5) fallback.
    """
    tot = centroid["total_contracts"]
    dur = centroid["avg_duration_months"]
    prem = centroid["pct_premium"]
    comm = centroid["pct_commercial"]
    swap = centroid["model_swap_rate"]

    # 1) high-volume B2B (centroidni klijent ima >15 ugovora)
    if tot >= 15:
        return "B2B Fleet Rotator"
    # 2) commercial / utility operator
    if comm >= 0.4:
        return "Utility Operator"
    # 3) jednodogovorni (priority over segment mix)
    if tot <= 1.5:
        return "Premium Single-Shot" if prem >= 0.5 else "Hesitant One-Shot"
    # 4) multi-contract premium
    if prem >= 0.4:
        return "Premium Loyalist"
    # 5) multi-contract long-term standard
    if dur >= 20:
        return "Long-Term Standard"
    return "Standard Cycler"


def fit_archetypes(
    df: pd.DataFrame,
    cutoff: pd.Period | None = None,
    n_clusters: int = N_ARCHETYPES,
    seed: int = DEFAULT_SEED,
) -> tuple[ArchetypeModel, pd.DataFrame]:
    """Fit KMeans + dodijeli labele. Vrati (model, klijent->arhetip frame)."""
    feats = client_features(df, cutoff=cutoff)
    X = feats[ARCHETYPE_FEATURES].fillna(0).values

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit(Xs)
    pca = PCA(n_components=2, random_state=seed).fit(Xs)

    # centroidi natrag u original scale za citljive labele
    centroids_orig = pd.DataFrame(
        scaler.inverse_transform(km.cluster_centers_),
        columns=ARCHETYPE_FEATURES,
    )
    labels: dict[int, str] = {}
    used: dict[str, int] = {}
    for cid in range(n_clusters):
        base = _human_label(centroids_orig.iloc[cid])
        if base in used:
            used[base] += 1
            labels[cid] = f"{base} #{used[base]}"
        else:
            used[base] = 1
            labels[cid] = base

    model = ArchetypeModel(
        scaler=scaler, kmeans=km, pca=pca,
        feature_cols=ARCHETYPE_FEATURES, labels=labels,
    )

    assignments = model.assign(feats).to_frame()
    assignments["cluster_id"] = km.labels_
    pca_coords = pca.transform(Xs)
    assignments["pca_x"] = pca_coords[:, 0]
    assignments["pca_y"] = pca_coords[:, 1]

    feats_full = feats.join(assignments)
    return model, feats_full


if __name__ == "__main__":
    from .data_loader import load_enriched_contracts

    df = load_enriched_contracts()
    model, feats = fit_archetypes(df)

    print(f"Klijenata: {len(feats)}")
    print()
    print("Distribucija arhetipova:")
    print(feats["archetype"].value_counts())
    print()
    print("Prosjek karakteristika po arhetipu:")
    summary = (
        feats.groupby("archetype")[ARCHETYPE_FEATURES].mean().round(2)
    )
    print(summary.to_string())
