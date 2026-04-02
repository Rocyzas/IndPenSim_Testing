"""
End-to-end test harness for global vs multi-phase GP dynamics on IndPenSim batches.

Covers:
1) Data loading/inspection and cleaning
2) Rule-based and K-means phase labelling
3) Supervised dynamics dataset construction
4) Global GP baseline
5) Multi-phase GP models
6) Performance comparison with significance tests
7) Simple open-loop policy optimization (surrogate objective)
8) Configurable CLI + plots + reusable module-like classes

Run example:
    python phase_gp_dynamics_test.py \
        --data_csv Mendeley_data/100_Batches_IndPenSim_V3.csv \
        --meta_csv Mendeley_data/100_Batches_IndPenSim_Statistics.csv \
        --out_dir results/phase_gp_test

Optional dependencies:
- scikit-learn (required for KMeans + GP)
- scipy (optional, for paired t-test)
- cma (optional, for CMA-ES)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, DotProduct, WhiteKernel
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    raise ImportError(
        "scikit-learn is required. Install with: pip install scikit-learn"
    ) from exc

try:
    from scipy.stats import ttest_rel
except ImportError:
    ttest_rel = None


# -----------------------------
# Shared configuration
# -----------------------------

STATE_CANDIDATES = [
    "Substrate concentration(S:g/L)",
    "Dissolved oxygen concentration(DO2:mg/L)",
    "Penicillin concentration(P:g/L)",
    "Vessel Volume(V:L)",
    "pH(pH:pH)",
    "Temperature(T:K)",
    "Oxygen Uptake Rate(OUR:(g min^{-1}))",
    "carbon dioxide percent in off-gas(CO2outgas:%)",
]

CONTROL_CANDIDATES = [
    "Aeration rate(Fg:L/h)",
    "Agitator RPM(RPM:RPM)",
    "Sugar feed rate(Fs:L/h)",
    "Acid flow rate(Fa:L/h)",
    "Base flow rate(Fb:L/h)",
    "Heating/cooling water flow rate(Fc:L/h)",
    "Water for injection/dilution(Fw:L/h)",
    "Air head pressure(pressure:bar)",
    "Dumped broth flow(Fremoved:L/h)",
    "PAA flow(Fpaa:PAA flow (L/h))",
    "Oil flow(Foil:L/hr)",
]

TIME_COL = "Time (h)"
BATCH_COL_CANDIDATES = [
    "2-PAT control(PAT_ref:PAT ref)",
    "Batch reference(Batch_ref:Batch ref)",
    "Batch ref",
    "Batch ID",
]


@dataclass
class ExperimentConfig:
    data_csv: str
    meta_csv: Optional[str]
    out_dir: str
    dt_hours: float = 0.2
    test_frac: float = 0.2
    val_frac: float = 0.2
    random_seed: int = 7
    label_methods: Tuple[str, ...] = ("rule", "kmeans")
    phase_counts: Tuple[int, ...] = (2, 3)
    use_pca_for_kmeans: bool = True
    kmeans_pca_components: int = 3
    smooth_window: int = 9
    gp_length_scale: float = 1.0
    gp_noise: float = 1e-4
    gp_alpha: float = 1e-6
    max_train_points: int = 20000
    rollout_horizon_steps: int = 150
    policy_segments: int = 8
    policy_population: int = 32
    policy_iters: int = 20
    use_cmaes: bool = True


# -----------------------------
# data_loader
# -----------------------------

class DataLoader:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    def load(self) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        data = pd.read_csv(self.cfg.data_csv)
        meta = pd.read_csv(self.cfg.meta_csv) if self.cfg.meta_csv else None
        return data, meta

    @staticmethod
    def _detect_batch_col(df: pd.DataFrame) -> str:
        # Prefer columns that behave like a true batch key:
        # moderate cardinality with repeated samples per key.
        candidates = [c for c in BATCH_COL_CANDIDATES if c in df.columns]

        if not candidates:
            candidates = [
                c for c in df.columns
                if (
                    ("batch" in str(c).lower() and "ref" in str(c).lower())
                    or ("pat_ref" in str(c).lower())
                )
            ]

        if not candidates:
            raise ValueError("Could not detect batch-id column.")

        stats = []
        for c in candidates:
            vals = pd.to_numeric(df[c], errors="coerce")
            n_non_null = int(vals.notna().sum())
            n_unique = int(vals.nunique(dropna=True))
            if n_unique <= 0 or n_non_null <= 0:
                continue
            avg_group_size = float(n_non_null) / float(n_unique)
            stats.append((c, n_unique, avg_group_size))

        if not stats:
            raise ValueError("Could not detect a usable batch-id column.")

        # Primary rule: plausible number of batches with repeated samples per batch.
        plausible = [
            (c, n_unique, avg_group_size)
            for (c, n_unique, avg_group_size) in stats
            if (10 <= n_unique <= 2000) and (avg_group_size >= 5.0)
        ]

        if plausible:
            # Prefer the candidate with the largest plausible batch count.
            best_col = sorted(plausible, key=lambda t: (t[1], -abs(t[1] - 100)), reverse=True)[0][0]
            return best_col

        best_col = None
        best_score = -1.0
        for c, n_unique, avg_group_size in stats:
            score = (0.1 * min(n_unique, 1000)) + avg_group_size
            if score > best_score:
                best_score = score
                best_col = c

        if best_col is None:
            raise ValueError("Could not detect a usable batch-id column.")
        return best_col

    @staticmethod
    def _drop_raman(df: pd.DataFrame) -> pd.DataFrame:
        # Raman columns are numeric strings (e.g., 2400, 2399, ...)
        keep = [c for c in df.columns if not str(c).strip().isdigit()]
        return df[keep].copy()

    @staticmethod
    def _standardize_column_name(col: str) -> str:
        out = col.lower().strip()
        repl = {
            " ": "_",
            "(": "",
            ")": "",
            "/": "_per_",
            "-": "_",
            "%": "pct",
            ":": "_",
            ",": "",
            "{": "",
            "}": "",
            "^": "",
        }
        for k, v in repl.items():
            out = out.replace(k, v)
        while "__" in out:
            out = out.replace("__", "_")
        return out

    def standardize_and_clean(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
        df = self._drop_raman(raw_df)
        batch_col = self._detect_batch_col(df)

        # Basic cleanup for malformed header artifacts.
        df.columns = [str(c).strip() for c in df.columns]

        # Keep rows with valid time and batch.
        if TIME_COL not in df.columns:
            raise ValueError(f"Missing time column: {TIME_COL}")

        df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce")
        df[batch_col] = pd.to_numeric(df[batch_col], errors="coerce")
        df = df.dropna(subset=[TIME_COL, batch_col]).copy()

        # Convert all non-id columns to numeric where possible.
        for c in df.columns:
            if c not in (batch_col,):
                df[c] = pd.to_numeric(df[c], errors="coerce")

        # Remove non-physical values for key variables.
        nonneg_cols = [
            "Substrate concentration(S:g/L)",
            "Dissolved oxygen concentration(DO2:mg/L)",
            "Penicillin concentration(P:g/L)",
            "Vessel Volume(V:L)",
            "Oxygen Uptake Rate(OUR:(g min^{-1}))",
            "Aeration rate(Fg:L/h)",
            "Sugar feed rate(Fs:L/h)",
            "Oil flow(Foil:L/hr)",
        ]
        for c in nonneg_cols:
            if c in df.columns:
                df.loc[df[c] < 0, c] = np.nan

        # Remove extreme pH/temperature outliers.
        if "pH(pH:pH)" in df.columns:
            df.loc[(df["pH(pH:pH)"] < 0) | (df["pH(pH:pH)"] > 14), "pH(pH:pH)"] = np.nan
        if "Temperature(T:K)" in df.columns:
            df.loc[(df["Temperature(T:K)"] < 250) | (df["Temperature(T:K)"] > 400), "Temperature(T:K)"] = np.nan

        # Interpolate within each batch.
        df = df.sort_values([batch_col, TIME_COL]).reset_index(drop=True)
        interp_cols = [c for c in df.columns if c not in (batch_col,)]
        df[interp_cols] = (
            df.groupby(batch_col, group_keys=False)[interp_cols]
            .apply(lambda g: g.interpolate(limit_direction="both"))
        )

        # Standardized naming map (for metadata export/use).
        std_map = {c: self._standardize_column_name(c) for c in df.columns}
        return df, std_map

    def resample_common_grid(self, df: pd.DataFrame) -> pd.DataFrame:
        batch_col = self._detect_batch_col(df)
        out_frames: List[pd.DataFrame] = []

        for b, g in df.groupby(batch_col):
            g = g.sort_values(TIME_COL)
            t0, t1 = float(g[TIME_COL].min()), float(g[TIME_COL].max())
            grid = np.arange(t0, t1 + 1e-9, self.cfg.dt_hours)
            rg = pd.DataFrame({TIME_COL: grid})

            merged = rg.merge(g, on=TIME_COL, how="left")
            merged[batch_col] = b

            num_cols = [c for c in merged.columns if c not in (batch_col,)]
            merged[num_cols] = merged[num_cols].interpolate(limit_direction="both")
            out_frames.append(merged)

        return pd.concat(out_frames, axis=0, ignore_index=True)


# -----------------------------
# phase_labeler
# -----------------------------

class PhaseLabeler:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.kmeans_models: Dict[int, KMeans] = {}
        self.kmeans_scalers: Dict[int, StandardScaler] = {}
        self.kmeans_pca: Dict[int, Optional[PCA]] = {}
        self.kmeans_feature_cols: List[str] = []

    @staticmethod
    def _majority_filter(labels: np.ndarray, window: int) -> np.ndarray:
        if window <= 1:
            return labels
        window = max(1, int(window))
        if window % 2 == 0:
            window += 1
        half = window // 2
        out = labels.copy()
        for i in range(len(labels)):
            lo, hi = max(0, i - half), min(len(labels), i + half + 1)
            vals, counts = np.unique(labels[lo:hi], return_counts=True)
            out[i] = vals[np.argmax(counts)]
        return out

    def _rule_label_single(self, row: pd.Series, params: Dict[str, float], phase_count: int) -> int:
        t = row.get(TIME_COL, np.nan)
        glucose = row.get("Substrate concentration(S:g/L)", np.nan)
        our = row.get("Oxygen Uptake Rate(OUR:(g min^{-1}))", np.nan)
        co2 = row.get("carbon dioxide percent in off-gas(CO2outgas:%)", np.nan)
        growth_proxy = row.get("growth_proxy", np.nan)

        if phase_count == 2:
            # Binary split: growth+transition vs production.
            is_prod = (
                (t >= params["prod_time_h"]) or
                (glucose <= params["glucose_low"]) or
                (our <= params["our_low"]) or
                (growth_proxy <= params["growth_low"])  # low growth indicates idiophase
            )
            return 1 if is_prod else 0

        # 3-phase logic.
        if t <= params["growth_end_time_h"] and glucose > params["glucose_mid"] and our >= params["our_mid"]:
            return 0  # initial growth

        is_transition = (
            (params["glucose_low"] < glucose <= params["glucose_mid"]) or
            (params["our_low"] < our < params["our_mid"]) or
            (co2 >= params["co2_transition"]) or
            (growth_proxy < params["growth_transition"])
        )
        if is_transition:
            return 1

        return 2  # idiophase / production

    def fit_rule(self, df: pd.DataFrame, phase_count: int) -> None:
        # Rule method has no fitted state.
        _ = df, phase_count

    def predict_rule(self, df: pd.DataFrame, phase_count: int) -> np.ndarray:
        params = {
            "growth_end_time_h": 40.0,
            "prod_time_h": 70.0,
            "glucose_mid": 20.0,
            "glucose_low": 8.0,
            "our_mid": 30.0,
            "our_low": 10.0,
            "co2_transition": 8.0,
            "growth_transition": 0.02,
            "growth_low": -0.01,
        }

        d = df.copy()
        if "Substrate concentration(S:g/L)" in d.columns:
            d["growth_proxy"] = -d["Substrate concentration(S:g/L)"].diff().fillna(0) / max(self.cfg.dt_hours, 1e-9)
        else:
            d["growth_proxy"] = 0.0

        labels = np.array([
            self._rule_label_single(row, params, phase_count) for _, row in d.iterrows()
        ], dtype=int)
        return self._majority_filter(labels, self.cfg.smooth_window)

    def _kmeans_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = [
            TIME_COL,
            "Substrate concentration(S:g/L)",
            "Dissolved oxygen concentration(DO2:mg/L)",
            "Oxygen Uptake Rate(OUR:(g min^{-1}))",
            "carbon dioxide percent in off-gas(CO2outgas:%)",
            "Penicillin concentration(P:g/L)",
            "Aeration rate(Fg:L/h)",
            "Sugar feed rate(Fs:L/h)",
            "Agitator RPM(RPM:RPM)",
        ]
        use = [c for c in features if c in df.columns]
        if len(use) < 4:
            raise ValueError("Not enough features for k-means labeling.")
        self.kmeans_feature_cols = use
        return df[use].copy()

    def fit_kmeans(self, df: pd.DataFrame, phase_count: int) -> None:
        X = self._kmeans_features(df).values
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        pca = None
        if self.cfg.use_pca_for_kmeans and Xs.shape[1] > self.cfg.kmeans_pca_components:
            pca = PCA(n_components=self.cfg.kmeans_pca_components, random_state=self.cfg.random_seed)
            Xs = pca.fit_transform(Xs)

        km = KMeans(n_clusters=phase_count, random_state=self.cfg.random_seed, n_init=20)
        km.fit(Xs)

        self.kmeans_models[phase_count] = km
        self.kmeans_scalers[phase_count] = scaler
        self.kmeans_pca[phase_count] = pca

    def predict_kmeans(self, df: pd.DataFrame, phase_count: int) -> np.ndarray:
        if phase_count not in self.kmeans_models:
            raise ValueError("KMeans model not fitted for this phase count.")
        X = df[self.kmeans_feature_cols].values
        scaler = self.kmeans_scalers[phase_count]
        pca = self.kmeans_pca[phase_count]

        Xs = scaler.transform(X)
        if pca is not None:
            Xs = pca.transform(Xs)

        labels = self.kmeans_models[phase_count].predict(Xs)

        # Re-order cluster ids to follow increasing mean time (phase progression).
        tmp = pd.DataFrame({"label": labels, "time": df[TIME_COL].values})
        ordered = tmp.groupby("label")["time"].mean().sort_values().index.tolist()
        remap = {old: new for new, old in enumerate(ordered)}
        labels = np.array([remap[int(l)] for l in labels], dtype=int)
        labels = self._majority_filter(labels, self.cfg.smooth_window)
        return labels

    def label_by_batch(self, df: pd.DataFrame, method: str, phase_count: int, batch_col: str) -> pd.DataFrame:
        out = []
        if method == "kmeans":
            self.fit_kmeans(df, phase_count)

        for b, g in df.groupby(batch_col):
            g = g.sort_values(TIME_COL).copy()
            if method == "rule":
                labels = self.predict_rule(g, phase_count)
            elif method == "kmeans":
                labels = self.predict_kmeans(g, phase_count)
            else:
                raise ValueError(f"Unsupported labeling method: {method}")
            g["phase_label"] = labels
            out.append(g)

        return pd.concat(out, axis=0, ignore_index=True)


# -----------------------------
# gp_trainer
# -----------------------------

class MultiOutputGP:
    """Independent GP per output dimension, sharing input scaler."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.x_scaler = StandardScaler()
        self.models: List[GaussianProcessRegressor] = []

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        Xs = self.x_scaler.fit_transform(X)
        self.models = []

        for j in range(Y.shape[1]):
            kernel = (
                1.0 * RBF(length_scale=self.cfg.gp_length_scale)
                + DotProduct(sigma_0=1.0)
                + WhiteKernel(noise_level=self.cfg.gp_noise)
            )
            gp = GaussianProcessRegressor(
                kernel=kernel,
                alpha=self.cfg.gp_alpha,
                normalize_y=True,
                random_state=self.cfg.random_seed,
                n_restarts_optimizer=1,
            )
            gp.fit(Xs, Y[:, j])
            self.models.append(gp)

    def predict(self, X: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        Xs = self.x_scaler.transform(X)
        means = []
        stds = []
        for gp in self.models:
            m, s = gp.predict(Xs, return_std=return_std)
            means.append(m)
            stds.append(s)
        M = np.vstack(means).T
        S = np.vstack(stds).T if return_std else np.zeros_like(M)
        return M, S


class GPTrainer:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    @staticmethod
    def build_dynamics_tuples(
        df: pd.DataFrame,
        batch_col: str,
        state_cols: List[str],
        control_cols: List[str],
    ) -> pd.DataFrame:
        rows = []
        for b, g in df.groupby(batch_col):
            g = g.sort_values(TIME_COL)
            x = g[state_cols].values
            u = g[control_cols].values
            p = g["phase_label"].values
            t = g[TIME_COL].values

            if len(g) < 2:
                continue

            dx = x[1:] - x[:-1]
            x_t = x[:-1]
            u_t = u[:-1]
            phase_t = p[:-1]
            t_t = t[:-1]

            block = pd.DataFrame({
                "batch": b,
                "time": t_t,
                "phase_label": phase_t,
            })
            for i, c in enumerate(state_cols):
                block[f"x__{c}"] = x_t[:, i]
                block[f"dx__{c}"] = dx[:, i]
            for i, c in enumerate(control_cols):
                block[f"u__{c}"] = u_t[:, i]

            rows.append(block)

        return pd.concat(rows, axis=0, ignore_index=True)

    def split_batches(self, tuples_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        batches = np.array(sorted(tuples_df["batch"].unique()))

        if len(batches) < 3:
            raise ValueError(
                "Need at least 3 unique batches for train/val/test split, "
                f"but found {len(batches)}. "
                "Check batch column detection and data cleaning; for IndPenSim V3, "
                "`2-PAT control(PAT_ref:PAT ref)` should typically provide batch IDs."
            )

        # Keep at least one batch in each split.
        n_batches = len(batches)
        n_test = max(1, int(round(self.cfg.test_frac * n_batches)))
        n_test = min(n_test, n_batches - 2)

        train_b, test_b = train_test_split(
            batches,
            test_size=n_test,
            random_state=self.cfg.random_seed,
            shuffle=True,
        )

        n_train_tmp = len(train_b)
        n_val = max(1, int(round(self.cfg.val_frac * n_train_tmp)))
        n_val = min(n_val, n_train_tmp - 1)

        train_b, val_b = train_test_split(
            train_b,
            test_size=n_val,
            random_state=self.cfg.random_seed,
            shuffle=True,
        )
        return {"train": train_b, "val": val_b, "test": test_b}

    @staticmethod
    def _xy_from_tuples(tuples_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        x_cols = [c for c in tuples_df.columns if c.startswith("x__")]
        u_cols = [c for c in tuples_df.columns if c.startswith("u__")]
        dx_cols = [c for c in tuples_df.columns if c.startswith("dx__")]
        X = tuples_df[x_cols + u_cols].values
        Y = tuples_df[dx_cols].values
        return X, Y, x_cols + u_cols, dx_cols

    def train_global(self, train_df: pd.DataFrame) -> MultiOutputGP:
        X, Y, _, _ = self._xy_from_tuples(train_df)
        if len(X) > self.cfg.max_train_points:
            idx = np.random.RandomState(self.cfg.random_seed).choice(len(X), self.cfg.max_train_points, replace=False)
            X = X[idx]
            Y = Y[idx]
        model = MultiOutputGP(self.cfg)
        model.fit(X, Y)
        return model

    def train_multiphase(self, train_df: pd.DataFrame, phase_count: int) -> Dict[int, MultiOutputGP]:
        models = {}
        for k in range(phase_count):
            dk = train_df[train_df["phase_label"] == k]
            if len(dk) < 50:
                continue
            X, Y, _, _ = self._xy_from_tuples(dk)
            if len(X) > self.cfg.max_train_points:
                idx = np.random.RandomState(self.cfg.random_seed + k).choice(len(X), self.cfg.max_train_points, replace=False)
                X = X[idx]
                Y = Y[idx]
            m = MultiOutputGP(self.cfg)
            m.fit(X, Y)
            models[k] = m
        return models


# -----------------------------
# predictive_evaluator
# -----------------------------

class PredictiveEvaluator:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    @staticmethod
    def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    @staticmethod
    def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_true - y_pred)))

    @staticmethod
    def _nll(y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray) -> float:
        var = np.maximum(y_std**2, 1e-8)
        nll = 0.5 * np.log(2 * np.pi * var) + 0.5 * ((y_true - y_pred) ** 2) / var
        return float(np.mean(nll))

    def one_step_metrics(self, model: MultiOutputGP, df: pd.DataFrame) -> Dict[str, float]:
        x_cols = [c for c in df.columns if c.startswith("x__")]
        u_cols = [c for c in df.columns if c.startswith("u__")]
        y_cols = [c for c in df.columns if c.startswith("dx__")]

        X = df[x_cols + u_cols].values
        Y = df[y_cols].values
        Yp, Ys = model.predict(X, return_std=True)

        return {
            "rmse": self._rmse(Y, Yp),
            "mae": self._mae(Y, Yp),
            "nll": self._nll(Y, Yp, Ys),
        }

    def one_step_metrics_multiphase(
        self,
        models: Dict[int, MultiOutputGP],
        df: pd.DataFrame,
    ) -> Dict[str, float]:
        x_cols = [c for c in df.columns if c.startswith("x__")]
        u_cols = [c for c in df.columns if c.startswith("u__")]
        y_cols = [c for c in df.columns if c.startswith("dx__")]

        ys_true = []
        ys_pred = []
        ys_std = []

        for phase, g in df.groupby("phase_label"):
            if phase not in models:
                continue
            X = g[x_cols + u_cols].values
            Y = g[y_cols].values
            Yp, Ys = models[phase].predict(X, return_std=True)
            ys_true.append(Y)
            ys_pred.append(Yp)
            ys_std.append(Ys)

        if not ys_true:
            return {"rmse": np.nan, "mae": np.nan, "nll": np.nan}

        Y = np.vstack(ys_true)
        Yp = np.vstack(ys_pred)
        Ys = np.vstack(ys_std)
        return {
            "rmse": self._rmse(Y, Yp),
            "mae": self._mae(Y, Yp),
            "nll": self._nll(Y, Yp, Ys),
        }

    def rollout_rmse(
        self,
        tuples_df: pd.DataFrame,
        state_cols: List[str],
        control_cols: List[str],
        global_model: Optional[MultiOutputGP] = None,
        phase_models: Optional[Dict[int, MultiOutputGP]] = None,
    ) -> Dict[int, float]:
        x_cols = [f"x__{c}" for c in state_cols]
        u_cols = [f"u__{c}" for c in control_cols]
        dx_cols = [f"dx__{c}" for c in state_cols]

        per_batch_rmse = {}

        for b, g in tuples_df.groupby("batch"):
            g = g.sort_values("time").reset_index(drop=True)
            if len(g) < 3:
                continue

            horizon = min(self.cfg.rollout_horizon_steps, len(g))
            x_true = g[x_cols].values[:horizon]
            u_true = g[u_cols].values[:horizon]
            dx_true = g[dx_cols].values[:horizon]
            p_true = g["phase_label"].values[:horizon]

            x_hat = np.zeros_like(x_true)
            x_hat[0] = x_true[0]

            for t in range(horizon - 1):
                inp = np.concatenate([x_hat[t], u_true[t]], axis=0).reshape(1, -1)

                if global_model is not None:
                    dx_hat, _ = global_model.predict(inp, return_std=True)
                else:
                    ph = int(p_true[t])
                    if phase_models is None or ph not in phase_models:
                        # fallback to any existing model if this phase model is missing
                        m = next(iter(phase_models.values()))
                    else:
                        m = phase_models[ph]
                    dx_hat, _ = m.predict(inp, return_std=True)

                x_hat[t + 1] = x_hat[t] + dx_hat.ravel()

            rmse = self._rmse(x_true[1:], x_hat[1:])
            per_batch_rmse[int(b)] = rmse

        return per_batch_rmse


# -----------------------------
# policy_optimizer
# -----------------------------

class PolicyOptimizer:
    """
    Open-loop policy parameterization + black-box optimization.

    Policy vector -> piecewise-constant multipliers on selected control channels.
    Objective surrogate: maximize final predicted penicillin while penalizing constraint violations.
    """

    def __init__(self, cfg: ExperimentConfig, state_cols: List[str], control_cols: List[str]):
        self.cfg = cfg
        self.state_cols = state_cols
        self.control_cols = control_cols

        self.pen_idx = self.state_cols.index("Penicillin concentration(P:g/L)")
        self.ph_idx = self.state_cols.index("pH(pH:pH)") if "pH(pH:pH)" in self.state_cols else None
        self.temp_idx = self.state_cols.index("Temperature(T:K)") if "Temperature(T:K)" in self.state_cols else None

        self.control_subset = [
            c for c in [
                "Sugar feed rate(Fs:L/h)",
                "Aeration rate(Fg:L/h)",
                "Agitator RPM(RPM:RPM)",
                "Air head pressure(pressure:bar)",
            ] if c in self.control_cols
        ]

    def _decode_policy(self, z: np.ndarray, horizon: int) -> np.ndarray:
        n_ctrl = len(self.control_subset)
        segs = self.cfg.policy_segments
        z = np.asarray(z).reshape(segs, n_ctrl)

        # Map unconstrained params to [0.7, 1.3] multipliers.
        mult = 0.7 + 0.6 / (1.0 + np.exp(-z))
        steps_per_seg = max(1, horizon // segs)

        M = np.zeros((horizon, n_ctrl))
        for s in range(segs):
            lo = s * steps_per_seg
            hi = horizon if s == segs - 1 else min(horizon, (s + 1) * steps_per_seg)
            M[lo:hi, :] = mult[s]
        return M

    def _simulate_surrogate(
        self,
        initial_x: np.ndarray,
        base_u: np.ndarray,
        model: Optional[MultiOutputGP] = None,
        phase_models: Optional[Dict[int, MultiOutputGP]] = None,
        phase_seq: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        horizon = base_u.shape[0]
        x = np.zeros((horizon, len(self.state_cols)))
        x[0] = initial_x

        for t in range(horizon - 1):
            inp = np.concatenate([x[t], base_u[t]], axis=0).reshape(1, -1)
            if model is not None:
                dx, _ = model.predict(inp, return_std=True)
            else:
                ph = int(phase_seq[t]) if phase_seq is not None else 0
                if phase_models is None or ph not in phase_models:
                    m = next(iter(phase_models.values()))
                else:
                    m = phase_models[ph]
                dx, _ = m.predict(inp, return_std=True)
            x[t + 1] = x[t] + dx.ravel()
        return x

    def _objective(self, x_traj: np.ndarray) -> float:
        final_pen = x_traj[-1, self.pen_idx]
        penalty = 0.0

        if self.ph_idx is not None:
            ph = x_traj[:, self.ph_idx]
            penalty += 5.0 * float(np.mean(np.maximum(0.0, 5.8 - ph) + np.maximum(0.0, ph - 7.8)))

        if self.temp_idx is not None:
            temp = x_traj[:, self.temp_idx]
            penalty += 2.0 * float(np.mean(np.maximum(0.0, 296.0 - temp) + np.maximum(0.0, temp - 302.0)))

        # Minimize negative objective.
        return float(-(final_pen - penalty))

    def optimize(
        self,
        initial_x: np.ndarray,
        base_u: np.ndarray,
        model: Optional[MultiOutputGP] = None,
        phase_models: Optional[Dict[int, MultiOutputGP]] = None,
        phase_seq: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        horizon = base_u.shape[0]
        n_ctrl = len(self.control_subset)
        dim = self.cfg.policy_segments * n_ctrl
        ctrl_idx = [self.control_cols.index(c) for c in self.control_subset]

        def eval_z(z: np.ndarray) -> float:
            policy_mult = self._decode_policy(z, horizon)
            u = base_u.copy()
            u[:, ctrl_idx] = u[:, ctrl_idx] * policy_mult
            x_traj = self._simulate_surrogate(
                initial_x=initial_x,
                base_u=u,
                model=model,
                phase_models=phase_models,
                phase_seq=phase_seq,
            )
            return self._objective(x_traj)

        z_best = np.zeros(dim)
        f_best = eval_z(z_best)

        if self.cfg.use_cmaes:
            try:
                import cma  # type: ignore

                es = cma.CMAEvolutionStrategy(np.zeros(dim), 0.8, {"popsize": self.cfg.policy_population})
                for _ in range(self.cfg.policy_iters):
                    xs = es.ask()
                    fs = [eval_z(np.asarray(x)) for x in xs]
                    es.tell(xs, fs)
                z_best = np.asarray(es.result.xbest)
                f_best = eval_z(z_best)
            except Exception:
                # Fallback random search if cma is unavailable.
                rs = np.random.RandomState(self.cfg.random_seed)
                for _ in range(self.cfg.policy_population * self.cfg.policy_iters):
                    z = rs.normal(0.0, 1.0, size=dim)
                    f = eval_z(z)
                    if f < f_best:
                        f_best = f
                        z_best = z
        else:
            rs = np.random.RandomState(self.cfg.random_seed)
            for _ in range(self.cfg.policy_population * self.cfg.policy_iters):
                z = rs.normal(0.0, 1.0, size=dim)
                f = eval_z(z)
                if f < f_best:
                    f_best = f
                    z_best = z

        best_mult = self._decode_policy(z_best, horizon)
        u_best = base_u.copy()
        u_best[:, ctrl_idx] = u_best[:, ctrl_idx] * best_mult
        x_best = self._simulate_surrogate(
            initial_x=initial_x,
            base_u=u_best,
            model=model,
            phase_models=phase_models,
            phase_seq=phase_seq,
        )

        return {
            "best_score": np.array([f_best]),
            "best_controls": u_best,
            "predicted_traj": x_best,
            "best_z": z_best,
        }


# -----------------------------
# Reporting helpers
# -----------------------------

def pick_existing(columns: List[str], candidates: List[str]) -> List[str]:
    return [c for c in candidates if c in columns]


def paired_ttest(x: List[float], y: List[float]) -> Dict[str, float]:
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) == 0 or len(y) == 0 or len(x) != len(y):
        return {"t_stat": np.nan, "p_value": np.nan}

    if ttest_rel is None:
        # Approximate fallback: return only mean difference if scipy missing.
        return {"t_stat": np.nan, "p_value": np.nan, "mean_diff": float(np.mean(x - y))}

    t_stat, p_val = ttest_rel(x, y)
    return {"t_stat": float(t_stat), "p_value": float(p_val)}


def safe_name(text: str) -> str:
    out = []
    for ch in text:
        if ch.isalnum() or ch in ("_", "-"):
            out.append(ch)
        else:
            out.append("_")
    token = "".join(out)
    while "__" in token:
        token = token.replace("__", "_")
    return token.strip("_") or "var"


def plot_error_distribution(
    global_rmse: List[float],
    phase_rmse: List[float],
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.boxplot([global_rmse, phase_rmse], labels=["Global GP", "Multi-phase GP"])
    ax.set_ylabel("Per-batch rollout RMSE")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_true_vs_pred_per_phase(
    tuples_test: pd.DataFrame,
    state_col: str,
    save_path: Path,
) -> None:
    x_col = f"x__{state_col}"
    dx_col = f"dx__{state_col}"

    fig, ax = plt.subplots(figsize=(9, 5))
    for ph, g in tuples_test.groupby("phase_label"):
        y_true = g[x_col].values + g[dx_col].values
        ax.plot(np.arange(len(y_true)), y_true, linewidth=1.0, alpha=0.8, label=f"True next state, phase {ph}")
    ax.set_title(f"True trajectories by phase: {state_col}")
    ax.set_xlabel("Sample index")
    ax.set_ylabel(state_col)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_series_by_phase_time(
    tuples_df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    have_data = False

    for ph, g in tuples_df.groupby("phase_label"):
        if value_col not in g.columns or g.empty:
            continue
        s = g[["time", value_col]].dropna()
        if s.empty:
            continue
        by_t = s.groupby("time", as_index=False)[value_col].mean().sort_values("time")
        if by_t.empty:
            continue
        have_data = True
        ax.plot(by_t["time"].values, by_t[value_col].values, linewidth=1.6, label=f"phase {ph}")

    if not have_data:
        plt.close(fig)
        return

    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_phase_occupancy_over_time(
    labeled_df: pd.DataFrame,
    save_path: Path,
) -> None:
    if labeled_df.empty:
        return

    share = (
        labeled_df.groupby(["time", "phase_label"]).size().reset_index(name="count")
    )
    total = share.groupby("time", as_index=False)["count"].sum().rename(columns={"count": "total"})
    share = share.merge(total, on="time", how="left")
    share["fraction"] = share["count"] / np.maximum(share["total"], 1)

    pivot = share.pivot(index="time", columns="phase_label", values="fraction").fillna(0.0)
    pivot = pivot.sort_index()
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    xs = pivot.index.values
    ys = [pivot[c].values for c in pivot.columns]
    labels = [f"phase {int(c)}" for c in pivot.columns]
    ax.stackplot(xs, ys, labels=labels, alpha=0.85)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Batch fraction")
    ax.set_title("Phase occupancy over time")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_phase_transition_matrix(
    labeled_df: pd.DataFrame,
    batch_col: str,
    save_path: Path,
) -> None:
    counts: Dict[Tuple[int, int], int] = {}

    for _, g in labeled_df.groupby(batch_col):
        p = g.sort_values(TIME_COL)["phase_label"].values.astype(int)
        if len(p) < 2:
            continue
        for i in range(len(p) - 1):
            key = (int(p[i]), int(p[i + 1]))
            counts[key] = counts.get(key, 0) + 1

    if not counts:
        return

    phases = sorted({a for a, _ in counts.keys()} | {b for _, b in counts.keys()})
    n = len(phases)
    idx = {ph: i for i, ph in enumerate(phases)}
    mat = np.zeros((n, n), dtype=float)

    for (a, b), c in counts.items():
        mat[idx[a], idx[b]] = c

    row_sum = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
    mat = mat / row_sum

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels([str(ph) for ph in phases])
    ax.set_yticklabels([str(ph) for ph in phases])
    ax.set_xlabel("Next phase")
    ax.set_ylabel("Current phase")
    ax.set_title("Phase transition matrix")

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_rollout_rmse_per_batch(
    common_batches: List[int],
    global_rmse: List[float],
    phase_rmse: List[float],
    save_path: Path,
) -> None:
    if not common_batches:
        return

    x = np.arange(len(common_batches))
    w = 0.42
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    ax.bar(x - w / 2, global_rmse, width=w, label="Global GP", alpha=0.85)
    ax.bar(x + w / 2, phase_rmse, width=w, label="Multi-phase GP", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in common_batches], rotation=45, ha="right")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Rollout RMSE")
    ax.set_title("Per-batch rollout RMSE")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_one_step_dx_parity(
    y_true: np.ndarray,
    y_pred_global: np.ndarray,
    y_pred_phase: np.ndarray,
    state_name: str,
    save_path: Path,
) -> None:
    if y_true.size == 0 or y_pred_global.size == 0:
        return

    true_vals = y_true.ravel()
    gp_vals = y_pred_global.ravel()
    mp_vals = y_pred_phase.ravel()

    finite_mask = np.isfinite(true_vals) & np.isfinite(gp_vals)
    if not np.any(finite_mask):
        return

    true_f = true_vals[finite_mask]
    gp_f = gp_vals[finite_mask]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharex=True, sharey=True)
    axes[0].scatter(true_f, gp_f, s=8, alpha=0.35)
    axes[0].set_title("Global GP")

    mp_mask = finite_mask & np.isfinite(mp_vals)
    if np.any(mp_mask):
        axes[1].scatter(true_vals[mp_mask], mp_vals[mp_mask], s=8, alpha=0.35, color="darkorange")
    axes[1].set_title("Multi-phase GP")

    lo = float(np.nanmin(true_f))
    hi = float(np.nanmax(true_f))
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        for ax in axes:
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, alpha=0.8)

    axes[0].set_ylabel("Predicted delta")
    for ax in axes:
        ax.set_xlabel("True delta")
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"One-step parity: {state_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_policy_objectives(scores: Dict[str, float], save_path: Path) -> None:
    names = list(scores.keys())
    vals = [scores[k] for k in names]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(names, vals, color=["steelblue", "darkorange"][: len(names)])
    ax.set_ylabel("Objective value (higher is better)")
    ax.set_title("Open-loop policy test on surrogate rollouts")
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


# -----------------------------
# Main orchestration
# -----------------------------

def run_experiment(cfg: ExperimentConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load, clean, inspect, resample.
    loader = DataLoader(cfg)
    raw_data, raw_meta = loader.load()
    clean_data, std_name_map = loader.standardize_and_clean(raw_data)
    data = loader.resample_common_grid(clean_data)
    batch_col = loader._detect_batch_col(data)

    # Determine state/control columns from available candidates.
    state_cols = pick_existing(list(data.columns), STATE_CANDIDATES)
    control_cols = pick_existing(list(data.columns), CONTROL_CANDIDATES)

    if len(state_cols) < 4 or len(control_cols) < 3:
        raise RuntimeError(
            "Not enough matching state/control columns found. "
            "Update STATE_CANDIDATES / CONTROL_CANDIDATES to match your dataset."
        )

    with open(out_dir / "data_inspection.json", "w", encoding="utf-8") as f:
        payload = {
            "n_rows": int(len(data)),
            "n_batches": int(data[batch_col].nunique()),
            "time_range_h": [float(data[TIME_COL].min()), float(data[TIME_COL].max())],
            "selected_state_cols": state_cols,
            "selected_control_cols": control_cols,
            "standardized_name_map": std_name_map,
        }
        if raw_meta is not None:
            payload["meta_rows"] = int(len(raw_meta))
        json.dump(payload, f, indent=2)

    evaluator = PredictiveEvaluator(cfg)
    trainer = GPTrainer(cfg)

    summary_rows = []

    for label_method in cfg.label_methods:
        for phase_count in cfg.phase_counts:
            t0 = time.perf_counter()

            # 2) Phase labeling.
            labeler = PhaseLabeler(cfg)
            labeled = labeler.label_by_batch(data, method=label_method, phase_count=phase_count, batch_col=batch_col)

            label_path = out_dir / f"phase_labels_{label_method}_{phase_count}ph.csv"
            labeled[[batch_col, TIME_COL, "phase_label"]].to_csv(label_path, index=False)

            # 3) Dynamics tuples and split by whole batches.
            tuples_df = trainer.build_dynamics_tuples(
                labeled,
                batch_col=batch_col,
                state_cols=state_cols,
                control_cols=control_cols,
            )
            splits = trainer.split_batches(tuples_df)

            tr = tuples_df[tuples_df["batch"].isin(splits["train"])].copy()
            va = tuples_df[tuples_df["batch"].isin(splits["val"])].copy()
            te = tuples_df[tuples_df["batch"].isin(splits["test"])].copy()

            # 4) Global GP.
            train_start = time.perf_counter()
            global_gp = trainer.train_global(tr)
            global_train_sec = time.perf_counter() - train_start

            pred_start = time.perf_counter()
            global_one_step = evaluator.one_step_metrics(global_gp, te)
            global_pred_ms = 1000.0 * (time.perf_counter() - pred_start) / max(1, len(te))

            global_roll = evaluator.rollout_rmse(
                tuples_df=te,
                state_cols=state_cols,
                control_cols=control_cols,
                global_model=global_gp,
            )

            # 5) Multi-phase GP.
            train_start = time.perf_counter()
            phase_gps = trainer.train_multiphase(tr, phase_count=phase_count)
            phase_train_sec = time.perf_counter() - train_start

            pred_start = time.perf_counter()
            phase_one_step = evaluator.one_step_metrics_multiphase(phase_gps, te)
            phase_pred_ms = 1000.0 * (time.perf_counter() - pred_start) / max(1, len(te))

            phase_roll = evaluator.rollout_rmse(
                tuples_df=te,
                state_cols=state_cols,
                control_cols=control_cols,
                phase_models=phase_gps,
            )

            # 6) Statistical comparison and reporting.
            common_batches = sorted(set(global_roll.keys()).intersection(phase_roll.keys()))
            gr = [global_roll[b] for b in common_batches]
            pr = [phase_roll[b] for b in common_batches]
            stats = paired_ttest(np.array(gr), np.array(pr))

            fig_suffix = f"{label_method}_{phase_count}ph"
            plot_error_distribution(
                global_rmse=gr,
                phase_rmse=pr,
                title=f"Rollout RMSE: {label_method}, {phase_count} phases",
                save_path=out_dir / f"error_distribution_{fig_suffix}.png",
            )
            plot_rollout_rmse_per_batch(
                common_batches=common_batches,
                global_rmse=gr,
                phase_rmse=pr,
                save_path=out_dir / f"rollout_rmse_per_batch_{fig_suffix}.png",
            )
            plot_true_vs_pred_per_phase(
                tuples_test=te,
                state_col=state_cols[2 if len(state_cols) > 2 else 0],
                save_path=out_dir / f"true_trajectory_by_phase_{fig_suffix}.png",
            )
            plot_phase_occupancy_over_time(
                labeled_df=labeled,
                save_path=out_dir / f"phase_occupancy_{fig_suffix}.png",
            )
            plot_phase_transition_matrix(
                labeled_df=labeled,
                batch_col=batch_col,
                save_path=out_dir / f"phase_transition_matrix_{fig_suffix}.png",
            )

            # Investigation pack: all selected states and controls over time by phase.
            for state in state_cols:
                x_col = f"x__{state}"
                plot_series_by_phase_time(
                    tuples_df=te,
                    value_col=x_col,
                    ylabel=state,
                    title=f"State profile by phase: {state}",
                    save_path=out_dir / f"state_profile_{safe_name(state)}_{fig_suffix}.png",
                )

            for ctrl in control_cols:
                u_col = f"u__{ctrl}"
                plot_series_by_phase_time(
                    tuples_df=te,
                    value_col=u_col,
                    ylabel=ctrl,
                    title=f"Control profile by phase: {ctrl}",
                    save_path=out_dir / f"control_profile_{safe_name(ctrl)}_{fig_suffix}.png",
                )

            # One-step parity plots for each state delta (global vs multiphase).
            x_cols = [c for c in te.columns if c.startswith("x__")]
            u_cols = [c for c in te.columns if c.startswith("u__")]
            dx_cols = [c for c in te.columns if c.startswith("dx__")]
            X_te = te[x_cols + u_cols].values
            Y_te = te[dx_cols].values
            Y_global, _ = global_gp.predict(X_te, return_std=True)
            Y_phase = np.full_like(Y_te, np.nan, dtype=float)

            for ph, g in te.groupby("phase_label"):
                if ph not in phase_gps:
                    continue
                mask = (te["phase_label"].values == ph)
                Xg = X_te[mask]
                Yg, _ = phase_gps[ph].predict(Xg, return_std=True)
                Y_phase[mask, :] = Yg

            for j, state in enumerate(state_cols):
                plot_one_step_dx_parity(
                    y_true=Y_te[:, [j]],
                    y_pred_global=Y_global[:, [j]],
                    y_pred_phase=Y_phase[:, [j]],
                    state_name=state,
                    save_path=out_dir / f"dx_parity_{safe_name(state)}_{fig_suffix}.png",
                )

            # 7) Open-loop policy optimization (surrogate-level comparison).
            policy_scores = {}
            policy_opt = PolicyOptimizer(cfg, state_cols=state_cols, control_cols=control_cols)

            b0 = int(common_batches[0]) if common_batches else int(te["batch"].iloc[0])
            g0 = te[te["batch"] == b0].sort_values("time").reset_index(drop=True)

            x0 = g0[[f"x__{c}" for c in state_cols]].values[0]
            u_base = g0[[f"u__{c}" for c in control_cols]].values
            p_seq = g0["phase_label"].values

            g_pol = policy_opt.optimize(
                initial_x=x0,
                base_u=u_base,
                model=global_gp,
            )
            mp_pol = policy_opt.optimize(
                initial_x=x0,
                base_u=u_base,
                phase_models=phase_gps,
                phase_seq=p_seq,
            )

            # Larger is better in report.
            policy_scores["global_gp"] = float(-g_pol["best_score"][0])
            policy_scores["multiphase_gp"] = float(-mp_pol["best_score"][0])
            plot_policy_objectives(policy_scores, out_dir / f"policy_objectives_{fig_suffix}.png")

            # 8) Persist summary row.
            summary_rows.append({
                "label_method": label_method,
                "phase_count": phase_count,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "n_test": int(len(te)),
                "global_one_step_rmse": global_one_step["rmse"],
                "global_one_step_mae": global_one_step["mae"],
                "global_one_step_nll": global_one_step["nll"],
                "multiphase_one_step_rmse": phase_one_step["rmse"],
                "multiphase_one_step_mae": phase_one_step["mae"],
                "multiphase_one_step_nll": phase_one_step["nll"],
                "global_rollout_rmse_mean": float(np.mean(gr)) if gr else np.nan,
                "multiphase_rollout_rmse_mean": float(np.mean(pr)) if pr else np.nan,
                "paired_t_stat": stats.get("t_stat", np.nan),
                "paired_t_p_value": stats.get("p_value", np.nan),
                "global_train_time_s": global_train_sec,
                "multiphase_train_time_s": phase_train_sec,
                "global_pred_latency_ms_per_sample": global_pred_ms,
                "multiphase_pred_latency_ms_per_sample": phase_pred_ms,
                "policy_obj_global_gp": policy_scores["global_gp"],
                "policy_obj_multiphase_gp": policy_scores["multiphase_gp"],
                "elapsed_s": time.perf_counter() - t0,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "experiment_summary.csv", index=False)

    with open(out_dir / "config_used.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    print("Saved results to:", out_dir)
    print(summary_df)


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> ExperimentConfig:
    p = argparse.ArgumentParser("IndPenSim phase-aware GP dynamics test")
    p.add_argument("--data_csv", type=str, default="Mendeley_data/100_Batches_IndPenSim_V3.csv")
    p.add_argument("--meta_csv", type=str, default="Mendeley_data/100_Batches_IndPenSim_Statistics.csv")
    p.add_argument("--out_dir", type=str, default="results/phase_gp_test")
    p.add_argument("--dt_hours", type=float, default=0.2)
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--random_seed", type=int, default=7)
    p.add_argument("--label_methods", type=str, default="rule,kmeans")
    p.add_argument("--phase_counts", type=str, default="2,3")
    p.add_argument("--smooth_window", type=int, default=9)
    p.add_argument("--gp_length_scale", type=float, default=1.0)
    p.add_argument("--gp_noise", type=float, default=1e-4)
    p.add_argument("--gp_alpha", type=float, default=1e-6)
    p.add_argument("--max_train_points", type=int, default=20000)
    p.add_argument("--rollout_horizon_steps", type=int, default=150)
    p.add_argument("--policy_segments", type=int, default=8)
    p.add_argument("--policy_population", type=int, default=32)
    p.add_argument("--policy_iters", type=int, default=20)
    p.add_argument("--no_cmaes", action="store_true")
    p.add_argument("--no_kmeans_pca", action="store_true")
    p.add_argument("--kmeans_pca_components", type=int, default=3)

    a = p.parse_args()

    return ExperimentConfig(
        data_csv=a.data_csv,
        meta_csv=a.meta_csv,
        out_dir=a.out_dir,
        dt_hours=a.dt_hours,
        test_frac=a.test_frac,
        val_frac=a.val_frac,
        random_seed=a.random_seed,
        label_methods=tuple([s.strip() for s in a.label_methods.split(",") if s.strip()]),
        phase_counts=tuple([int(s) for s in a.phase_counts.split(",") if s.strip()]),
        smooth_window=a.smooth_window,
        gp_length_scale=a.gp_length_scale,
        gp_noise=a.gp_noise,
        gp_alpha=a.gp_alpha,
        max_train_points=a.max_train_points,
        rollout_horizon_steps=a.rollout_horizon_steps,
        policy_segments=a.policy_segments,
        policy_population=a.policy_population,
        policy_iters=a.policy_iters,
        use_cmaes=not a.no_cmaes,
        use_pca_for_kmeans=not a.no_kmeans_pca,
        kmeans_pca_components=a.kmeans_pca_components,
    )


if __name__ == "__main__":
    cfg = parse_args()
    run_experiment(cfg)
