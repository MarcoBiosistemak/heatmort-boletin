"""The model bundle exported on Hyperion (heatmort publish --step export): plain tables, no refitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


class Bundle:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not (self.path / "meta.json").exists():
            raise FileNotFoundError(f"no model bundle in {self.path} (copy the folder exported on Hyperion here)")
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        self.L = int(self.meta["lag_max"])
        self.max_lead = int(self.meta["max_lead"])
        self.prov = pd.read_csv(self.path / "provinces.csv").set_index("prov")
        self.provs = [int(p) for p in self.prov.index]
        z = np.load(self.path / "curves.npz")
        self.grid = z["grid"]
        self.C = {p: float(z[f"C_{p}"][0]) for p in self.provs}
        self.G = {p: z[f"G_{p}"] for p in self.provs}
        self.lp = {p: z[f"lp_{p}"].astype(float) for p in self.provs}
        b = pd.read_csv(self.path / "baseline.csv", parse_dates=["date"])
        self.baseline = {p: g.set_index("date")[["eta0", "mu_clim"]] for p, g in b.groupby("prov")}
        zf = self.path / "zones.csv"
        self.zones = pd.read_csv(zf) if zf.exists() else pd.DataFrame()
        w = np.load(self.path / "weights.npz")
        self.W = sp.csr_matrix((w["data"], w["indices"], w["indptr"]), shape=tuple(w["shape"]))
        self.lat, self.lon, self.w_provs = w["lat"], w["lon"], [int(p) for p in w["provs"]]
        bf = self.path / "bias.csv"
        self.bias = pd.read_csv(bf) if bf.exists() else pd.DataFrame(columns=["prov", "lead", "month", "tmean", "tmax"])
        self.history = pd.read_csv(self.path / "history.csv", parse_dates=["date"])
        ef = self.path / "evaluation.json"
        cf = self.path / "calibration.json"
        self.calibration = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
        self.evaluation = json.loads(ef.read_text(encoding="utf-8")) if ef.exists() else {}

    # ------------------------------------------------------------------------------------------------ model terms
    def eta_cb(self, p: int, lagmat: np.ndarray) -> np.ndarray:
        """Temperature term of the predictive DLNM for rows of lagged temperatures (n, L+1): lag l = x_{t-l}."""
        G = self.G[p]
        out = np.full(lagmat.shape[0], self.C[p])
        for l in range(self.L + 1):
            out += np.interp(lagmat[:, l], self.grid, G[l])
        return out

    def heat_lp(self, p: int, x: np.ndarray) -> np.ndarray:
        """Draws of the heat log relative risk vs the MMT at temperatures x: (n_draws, len(x))."""
        lp = self.lp[p]
        return np.stack([np.interp(x, self.grid, lp[k]) for k in range(lp.shape[0])])

    def cum_lp(self, p: int, x: np.ndarray) -> np.ndarray:
        """Log relative risk, added up over all the delays, of a day at temperature x against the optimum temperature."""
        g = self.C[p] + self.G[p].sum(axis=0)
        return np.interp(x, self.grid, g) - np.interp(float(self.prov.loc[p, "mmt"]), self.grid, g)

    def corrected(self, prob: float, lead: int) -> float:
        """Probability corrected with the past summers (the raw ones are too extreme); unchanged without calibration.json."""
        c = self.calibration
        if not c or not np.isfinite(prob):
            return prob
        q = min(max(prob, 0.0025), 0.9975)
        a, b = np.interp(lead, c["leads"], c["a"]), np.interp(lead, c["leads"], c["b"])
        return float(1 / (1 + np.exp(-(a + b * np.log(q / (1 - q))))))

    def base(self, p: int, dates: pd.DatetimeIndex, col: str) -> np.ndarray:
        return self.baseline[p][col].reindex(dates).to_numpy(float)

    def bias_for(self, p: int, lead: int, month: int, var: str) -> float:
        b = self.bias
        r = b[(b["prov"] == p) & (b["lead"] == lead) & (b["month"] == month)]
        if not len(r):
            r = b[(b["prov"] == p) & (b["lead"] == lead) & (b["month"] == 0)]
        return float(r[var].iloc[0]) if len(r) and np.isfinite(r[var].iloc[0]) else 0.0
