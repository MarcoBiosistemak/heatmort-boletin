"""What counts as a high-mortality day at each time of the year.

A high-mortality day is a day whose deaths exceed the expected number (MoMo) by more than the third quartile of that excess in
2015-2019 (one day in four). Daily deaths vary more in winter than in summer, so one cut-off for the whole year would call many
ordinary winter days "high". June-September keep the cut-off of the bundle, the one evaluated with archived forecasts; the
other months use the days of 2015-2019 within one month of them.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("bulletin.season")
EVALUATED = (6, 7, 8, 9)
MIN_DAYS = 200


def thresholds(full: pd.DataFrame, bundle, rates: dict) -> pd.DataFrame:
    """full: prov, date, deaths, base (all years MoMo publishes) -> prov, month, thr (deaths above expected), rate (usual
    share of high-mortality days since 2023), n (reference days), source."""
    d = full.dropna(subset=["deaths", "base"]).copy()
    d["ex"], d["y"], d["m"] = d["deaths"] - d["base"], d["date"].dt.year, d["date"].dt.month
    last = d["date"].max() - pd.Timedelta(days=30) if len(d) else pd.NaT      # the last month is still provisional
    rows = []
    for p in bundle.provs:
        g = d[d["prov"] == p]
        for m in range(1, 13):
            thr, rate, n, src = float(bundle.prov.loc[p, "thr_high"]), float(rates.get(p, 0.22)), 0, "bundle"
            if m not in EVALUATED:
                w = g[g["m"].isin([(m - 2) % 12 + 1, m, m % 12 + 1])]
                ref = w[w["y"].between(2015, 2019)]
                if len(ref) >= MIN_DAYS:
                    thr, n, src = float(ref["ex"].quantile(0.75)), len(ref), "momo 2015-2019"
                    new = w[(w["y"] >= 2023) & (w["date"] <= last)]
                    rate = float((new["ex"] > thr).mean()) if len(new) >= 60 else 0.25
                else:
                    rate, src = 0.25, "bundle (no reference years)"
            rows.append((p, m, round(thr, 3), round(rate, 3), n, src))
    return pd.DataFrame(rows, columns=["prov", "month", "thr", "rate", "n", "source"])


def load(full: pd.DataFrame | None, bundle, rates: dict, cache: Path) -> pd.DataFrame:
    """Fresh thresholds when MoMo's file has the reference years; otherwise the last ones saved; otherwise the bundle's."""
    empty = pd.DataFrame(columns=["prov", "date", "deaths", "base"]).astype({"date": "datetime64[ns]"})
    t = thresholds(empty if full is None else full, bundle, rates)
    if (t["source"] == "momo 2015-2019").any():
        cache.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(cache, index=False)
        return t
    if cache.exists():
        log.warning("no reference years in MoMo's file today: using the saved seasonal thresholds")
        return pd.read_csv(cache)
    log.warning("no seasonal thresholds available: using the summer ones")
    return t
