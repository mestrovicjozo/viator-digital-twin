"""Faza 2 — Behavior modeli.

Gradi panel (klijent x mjesec x stanje + makro) iz povijesti i trenira:
  1. ActionModel: P(action | archetype, state, macro) — multinomial
  2. SegmentModel: P(segment | archetype, state, macro)
  3. DurationModel: P(duration_tier | archetype, state, segment)
  4. KmModel: P(monthly_km | archetype, segment) — quantile-friendly Gaussian

Akcije: 'none', 'new_contract', 'churn_flag' (churn flag se aktivira po
threshold pravilu izvan modela)
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from .config import (
    MACRO_INDICATORS, CHURN_THRESHOLD_MONTHS, DEFAULT_SEED, DEFAULT_CUTOFF,
)

ACTIONS = ["none", "new_contract"]   # 'churn' je derivirano stanje
SEGMENTS = ["standard", "premium", "commercial"]
DURATION_TIERS = [11, 12, 23, 24, 35, 36, 47, 48]  # standardne tier vrijednosti

STATE_FEATURES_NUM = [
    "active_contracts", "months_since_last_action",
    "total_contracts_to_date", "pct_premium_so_far",
    "pct_commercial_so_far", "pct_standard_so_far",
]


@dataclass
class BehaviorModels:
    action_model: LogisticRegression
    action_encoder: LabelEncoder
    archetype_encoder: LabelEncoder
    segment_model: LogisticRegression
    segment_encoder: LabelEncoder
    duration_model: LogisticRegression
    duration_encoder: LabelEncoder
    km_means: dict[tuple[str, str], float]    # (archetype, segment) -> mean km
    km_sds: dict[tuple[str, str], float]
    feature_cols: list[str]
    macro_cols: list[str]
    base_month: pd.Period
    _latest_t: float = 0.0

    def t_for_month(self, month: pd.Period) -> float:
        return float((month - self.base_month).n)

    # ── inference helpers ───────────────────────────────────────
    def _x_row(
        self, archetype: str, state: dict, macro_row: pd.Series,
        t_index: float | None = None,
    ) -> np.ndarray:
        try:
            arch_id = self.archetype_encoder.transform([archetype])[0]
        except ValueError:
            arch_id = 0
        t = t_index if t_index is not None else self._latest_t
        feats = [arch_id, t]
        feats += [state.get(c, 0.0) for c in STATE_FEATURES_NUM]
        feats += [macro_row.get(c, 0.0) for c in self.macro_cols]
        return np.array(feats, dtype=float).reshape(1, -1)

    def predict_action(
        self, archetype: str, state: dict, macro_row: pd.Series,
        t_index: float | None = None,
    ) -> dict[str, float]:
        x = self._x_row(archetype, state, macro_row, t_index=t_index)
        probs = self.action_model.predict_proba(x)[0]
        return {self.action_encoder.inverse_transform([i])[0]: p for i, p in enumerate(probs)}

    def sample_action(
        self, archetype: str, state: dict, macro_row: pd.Series, rng: np.random.Generator,
        t_index: float | None = None,
    ) -> str:
        probs = self.predict_action(archetype, state, macro_row, t_index=t_index)
        keys = list(probs.keys())
        return rng.choice(keys, p=np.array([probs[k] for k in keys]))

    def sample_segment(
        self, archetype: str, state: dict, macro_row: pd.Series, rng: np.random.Generator,
        t_index: float | None = None,
    ) -> str:
        x = self._x_row(archetype, state, macro_row, t_index=t_index)
        probs = self.segment_model.predict_proba(x)[0]
        keys = self.segment_encoder.inverse_transform(np.arange(len(probs)))
        return rng.choice(keys, p=probs)

    def sample_duration(
        self, archetype: str, segment: str, state: dict, macro_row: pd.Series,
        rng: np.random.Generator,
        t_index: float | None = None,
    ) -> int:
        # ucinkovito: napravi mali extended vector s segmentom kao one-hot
        x = self._x_row(archetype, state, macro_row, t_index=t_index).flatten()
        seg_oh = np.array([1.0 if s == segment else 0.0 for s in SEGMENTS])
        xfull = np.concatenate([x, seg_oh]).reshape(1, -1)
        probs = self.duration_model.predict_proba(xfull)[0]
        keys = self.duration_encoder.inverse_transform(np.arange(len(probs)))
        return int(rng.choice(keys, p=probs))

    def sample_km(
        self, archetype: str, segment: str, rng: np.random.Generator,
    ) -> float:
        mu = self.km_means.get((archetype, segment), 2500.0)
        sd = self.km_sds.get((archetype, segment), 800.0)
        val = rng.normal(mu, max(sd, 200.0))
        return float(np.clip(val, 500, 8000))

    # ── Vektorizirani API ─────────────────────────────────────
    def batch_action_probs(
        self, archetypes: list[str], states: list[dict], macro_row: pd.Series,
        t_index: float,
    ) -> np.ndarray:
        """Vrati matricu (n_agents, n_actions) vjerojatnosti."""
        if not archetypes:
            return np.zeros((0, len(self.action_encoder.classes_)))
        # mapiraj arhetipove (fallback na 0 za unknown)
        arch_ids = np.array([
            self.archetype_encoder.transform([a])[0]
            if a in self.archetype_encoder.classes_ else 0
            for a in archetypes
        ], dtype=float)
        state_arr = np.array([
            [s.get(c, 0.0) for c in STATE_FEATURES_NUM] for s in states
        ], dtype=float)
        n = len(archetypes)
        macro_vec = np.tile(
            macro_row[self.macro_cols].fillna(0).values.astype(float),
            (n, 1),
        )
        t_vec = np.full((n, 1), t_index)
        X = np.column_stack([arch_ids.reshape(-1, 1), t_vec, state_arr, macro_vec])
        return self.action_model.predict_proba(X)

    def batch_segment_probs(
        self, archetypes: list[str], states: list[dict], macro_row: pd.Series,
        t_index: float,
    ) -> np.ndarray:
        if not archetypes:
            return np.zeros((0, len(self.segment_encoder.classes_)))
        arch_ids = np.array([
            self.archetype_encoder.transform([a])[0]
            if a in self.archetype_encoder.classes_ else 0
            for a in archetypes
        ], dtype=float)
        state_arr = np.array([
            [s.get(c, 0.0) for c in STATE_FEATURES_NUM] for s in states
        ], dtype=float)
        n = len(archetypes)
        macro_vec = np.tile(
            macro_row[self.macro_cols].fillna(0).values.astype(float), (n, 1),
        )
        t_vec = np.full((n, 1), t_index)
        X = np.column_stack([arch_ids.reshape(-1, 1), t_vec, state_arr, macro_vec])
        return self.segment_model.predict_proba(X)

    def batch_duration_probs(
        self, archetypes: list[str], segments: list[str], states: list[dict],
        macro_row: pd.Series, t_index: float,
    ) -> np.ndarray:
        if not archetypes:
            return np.zeros((0, len(self.duration_encoder.classes_)))
        arch_ids = np.array([
            self.archetype_encoder.transform([a])[0]
            if a in self.archetype_encoder.classes_ else 0
            for a in archetypes
        ], dtype=float)
        state_arr = np.array([
            [s.get(c, 0.0) for c in STATE_FEATURES_NUM] for s in states
        ], dtype=float)
        n = len(archetypes)
        macro_vec = np.tile(
            macro_row[self.macro_cols].fillna(0).values.astype(float), (n, 1),
        )
        t_vec = np.full((n, 1), t_index)
        seg_oh = np.array([
            [1.0 if s == seg else 0.0 for seg in SEGMENTS] for s in segments
        ], dtype=float)
        X = np.column_stack([arch_ids.reshape(-1, 1), t_vec, state_arr, macro_vec, seg_oh])
        return self.duration_model.predict_proba(X)


# ─────────────────────────────────────────────────────────────────
def build_monthly_panel(
    df: pd.DataFrame, archetypes: pd.DataFrame, macro: pd.DataFrame,
    cutoff: pd.Period | None = None,
) -> pd.DataFrame:
    """Konstruiraj panel: (client, month) -> state + action + macro.

    Za svakog klijenta razmatra mjesece od 1. ugovora do `cutoff` (ili kraja).
    """
    df = df.copy()
    df["activation_month"] = df["activation"].dt.to_period("M")
    if cutoff is not None:
        df = df[df["activation_month"] <= cutoff]

    # global obs range
    obs_end = cutoff if cutoff is not None else df["activation_month"].max()

    panel_rows = []
    macro = macro.copy()

    # za brzinu — pripremi po-klijent strukture
    client_groups = df.groupby("client")
    for client, g in client_groups:
        if client not in archetypes.index:
            continue
        arch = archetypes.loc[client, "archetype"]
        first_m = g["activation_month"].min()
        if pd.isna(first_m):
            continue

        # mjesecni redoslijed aktivacija
        events_by_month = g.set_index("activation_month")
        all_months = pd.period_range(first_m, obs_end, freq="M")
        active_contracts = 0
        active_end_months: list[pd.Period] = []  # do kojih mjeseci traju aktivni ugovori
        total_to_date = 0
        last_action_month = first_m
        seg_counts = {s: 0 for s in SEGMENTS}

        for m in all_months:
            # expire ugovori cije je end_by_activation prosao
            active_end_months = [em for em in active_end_months if em > m]
            active_contracts = len(active_end_months)

            macro_row = macro.loc[m] if m in macro.index else macro.iloc[-1]

            # je li bilo aktivacije ovog mjeseca?
            if m in events_by_month.index:
                evs = events_by_month.loc[[m]] if not isinstance(events_by_month.loc[m], pd.Series) else pd.DataFrame([events_by_month.loc[m]])
                for _, ev in evs.iterrows():
                    state = {
                        "active_contracts": active_contracts,
                        "months_since_last_action": (m - last_action_month).n,
                        "total_contracts_to_date": total_to_date,
                        "pct_premium_so_far": seg_counts["premium"] / max(total_to_date, 1),
                        "pct_commercial_so_far": seg_counts["commercial"] / max(total_to_date, 1),
                        "pct_standard_so_far": seg_counts["standard"] / max(total_to_date, 1),
                    }
                    panel_rows.append({
                        "client": client, "month": m, "archetype": arch,
                        "action": "new_contract", "segment_chosen": ev["segment"],
                        "duration_chosen": int(ev["duration_months"]) if pd.notna(ev["duration_months"]) else 12,
                        "km_chosen": ev["monthly_km"],
                        **state,
                        **{c: macro_row[c] for c in MACRO_INDICATORS},
                    })
                    # azuriraj stanje
                    end_m = pd.Period(ev["end_by_activation"], freq="M") if pd.notna(ev["end_by_activation"]) else m
                    active_end_months.append(end_m)
                    total_to_date += 1
                    last_action_month = m
                    if ev["segment"] in seg_counts:
                        seg_counts[ev["segment"]] += 1
            else:
                # ako je klijent jos "ziv" (unutar churn praga), snimi 'none' s manjom vjerojatnoscu
                if (m - last_action_month).n <= CHURN_THRESHOLD_MONTHS:
                    state = {
                        "active_contracts": active_contracts,
                        "months_since_last_action": (m - last_action_month).n,
                        "total_contracts_to_date": total_to_date,
                        "pct_premium_so_far": seg_counts["premium"] / max(total_to_date, 1),
                        "pct_commercial_so_far": seg_counts["commercial"] / max(total_to_date, 1),
                        "pct_standard_so_far": seg_counts["standard"] / max(total_to_date, 1),
                    }
                    panel_rows.append({
                        "client": client, "month": m, "archetype": arch,
                        "action": "none", "segment_chosen": None,
                        "duration_chosen": None, "km_chosen": None,
                        **state,
                        **{c: macro_row[c] for c in MACRO_INDICATORS},
                    })

    panel = pd.DataFrame(panel_rows)
    return panel


def fit_behavior(
    panel: pd.DataFrame, seed: int = DEFAULT_SEED,
) -> BehaviorModels:
    """Trenira sve sub-modele iz monthly panela."""
    if panel.empty:
        raise ValueError("Empty panel — provjeri build_monthly_panel.")

    macro_cols = MACRO_INDICATORS

    # t_index = mjeseci od pocetka opservacijskog razdoblja
    base_month = panel["month"].min()
    panel = panel.copy()
    panel["t_index"] = panel["month"].apply(lambda p: (p - base_month).n).astype(float)

    # ── 1. Action model ────────────────────────────────────────
    arch_enc = LabelEncoder().fit(panel["archetype"])
    act_enc = LabelEncoder().fit(panel["action"])

    X_act = np.column_stack([
        arch_enc.transform(panel["archetype"]),
        panel["t_index"].values,
        panel[STATE_FEATURES_NUM].fillna(0).values,
        panel[macro_cols].fillna(0).values,
    ])
    y_act = act_enc.transform(panel["action"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Kompromis izmedu vjerojatnosne kalibracije i osjetljivosti:
        # blago weight-iranje minority klase + jaca regularizacija (C=0.3)
        # da koeficijent na t_index ne eksplodira sa realnim makro padom unemp.
        action_model = LogisticRegression(
            max_iter=500, class_weight={0: 2.0, 1: 1.0},
            C=0.3, random_state=seed,
        ).fit(X_act, y_act)

    # ── 2. Segment model (samo gdje je new_contract) ───────────
    sub = panel[panel["action"] == "new_contract"].copy()
    sub = sub[sub["segment_chosen"].isin(SEGMENTS)]
    seg_enc = LabelEncoder().fit(sub["segment_chosen"])
    X_seg = np.column_stack([
        arch_enc.transform(sub["archetype"]),
        sub["t_index"].values,
        sub[STATE_FEATURES_NUM].fillna(0).values,
        sub[macro_cols].fillna(0).values,
    ])
    y_seg = seg_enc.transform(sub["segment_chosen"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        segment_model = LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=seed,
        ).fit(X_seg, y_seg)

    # ── 3. Duration model ──────────────────────────────────────
    # snap durations to nearest tier
    sub["dur_tier"] = sub["duration_chosen"].apply(
        lambda d: min(DURATION_TIERS, key=lambda t: abs(t - int(d))) if pd.notna(d) else 12
    )
    dur_enc = LabelEncoder().fit(sub["dur_tier"])

    seg_oh = pd.get_dummies(sub["segment_chosen"]).reindex(columns=SEGMENTS, fill_value=0).values.astype(float)
    X_dur = np.column_stack([
        arch_enc.transform(sub["archetype"]),
        sub["t_index"].values,
        sub[STATE_FEATURES_NUM].fillna(0).values,
        sub[macro_cols].fillna(0).values,
        seg_oh,
    ])
    y_dur = dur_enc.transform(sub["dur_tier"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        duration_model = LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=seed,
        ).fit(X_dur, y_dur)

    # ── 4. Km Gaussian po (archetype, segment) ────────────────
    km_means: dict[tuple[str, str], float] = {}
    km_sds: dict[tuple[str, str], float] = {}
    grp = sub.dropna(subset=["km_chosen"]).groupby(["archetype", "segment_chosen"])
    for (a, s), gx in grp:
        km_means[(a, s)] = float(gx["km_chosen"].mean())
        km_sds[(a, s)] = float(gx["km_chosen"].std()) if len(gx) > 1 else 600.0
    # fill gaps with overall
    overall_mean = float(sub["km_chosen"].mean())
    overall_sd = float(sub["km_chosen"].std())
    for a in arch_enc.classes_:
        for s in SEGMENTS:
            km_means.setdefault((a, s), overall_mean)
            km_sds.setdefault((a, s), overall_sd if overall_sd > 0 else 800.0)

    return BehaviorModels(
        action_model=action_model, action_encoder=act_enc,
        archetype_encoder=arch_enc,
        segment_model=segment_model, segment_encoder=seg_enc,
        duration_model=duration_model, duration_encoder=dur_enc,
        km_means=km_means, km_sds=km_sds,
        feature_cols=STATE_FEATURES_NUM,
        macro_cols=macro_cols,
        base_month=base_month,
        _latest_t=float(panel["t_index"].max()),
    )


if __name__ == "__main__":
    from .data_loader import load_enriched_contracts
    from .archetypes import fit_archetypes
    from .macro import load_macro

    df = load_enriched_contracts()
    cutoff = pd.Period(DEFAULT_CUTOFF, freq="M")

    print("Fit archetypes ...")
    _, feats = fit_archetypes(df, cutoff=cutoff)
    archetypes = feats[["archetype"]]

    print("Load macro ...")
    macro = load_macro()

    print("Build panel ...")
    panel = build_monthly_panel(df, archetypes, macro, cutoff=cutoff)
    print(f"  panel redaka: {len(panel)}")
    print(f"  action distribucija:")
    print(panel["action"].value_counts())
    print()

    print("Train behavior ...")
    bm = fit_behavior(panel)
    print(f"  Action classes: {list(bm.action_encoder.classes_)}")
    print(f"  Segment classes: {list(bm.segment_encoder.classes_)}")
    print(f"  Duration tiers: {list(bm.duration_encoder.classes_)}")
    print(f"  Archetype classes: {list(bm.archetype_encoder.classes_)}")
    print()

    # Sanity inference test
    rng = np.random.default_rng(42)
    macro_row = macro.iloc[-1]
    test_state = {
        "active_contracts": 2, "months_since_last_action": 6,
        "total_contracts_to_date": 4, "pct_premium_so_far": 0.2,
        "pct_commercial_so_far": 0.0, "pct_standard_so_far": 0.8,
    }
    print("Sample inference — Long-Term Standard:")
    probs = bm.predict_action("Long-Term Standard", test_state, macro_row)
    print(f"  P(action): {probs}")
    for _ in range(3):
        a = bm.sample_action("Long-Term Standard", test_state, macro_row, rng)
        if a == "new_contract":
            seg = bm.sample_segment("Long-Term Standard", test_state, macro_row, rng)
            dur = bm.sample_duration("Long-Term Standard", seg, test_state, macro_row, rng)
            km = bm.sample_km("Long-Term Standard", seg, rng)
            print(f"  -> {a} | {seg} | {dur} mj | {km:.0f} km/mj")
        else:
            print(f"  -> {a}")
