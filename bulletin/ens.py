"""Today's ECMWF ensemble (open data, CC-BY-4.0) -> population-weighted daily values per province and member.

Only two fields are needed: 2-m temperature (6-hourly samples -> daily mean) and the 6-hour maximum 2-m temperature
(-> daily maximum). The aggregation to local days repeats the one used for the archived (TIGGE) ensembles on which the
model was evaluated: leads >= 1, local civil days of the province, days with at least 3 samples.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("bulletin.ens")
PARAMS = {"2t": "t2m", "mx2t6": "tmax6"}


def steps_for(max_lead: int) -> list[int]:
    return list(range(24, 24 * (max_lead + 1) + 1, 6))


def download(date: pd.Timestamp | None, folder: Path, max_lead: int, sources=("azure", "aws", "ecmwf"),
             members: str = "pf") -> tuple[pd.Timestamp, list[Path]]:
    """Retrieve the 00 UTC ensemble (latest available if ``date`` is None). Returns (run date, GRIB files)."""
    from ecmwf.opendata import Client

    folder.mkdir(parents=True, exist_ok=True)
    steps = steps_for(max_lead)
    last_err = None
    for src in sources:
        try:
            c = Client(source=src, model="ifs", resol="0p25", maximum_retries=3, retry_after=30)
            run = pd.Timestamp(date) if date is not None else pd.Timestamp(
                c.latest(time=0, stream="enfo", type="pf", step=max(steps), param="2t"))
            run = run.normalize()
            files = []
            for typ in [t for t in ("pf", "cf") if t in members.split(",") or members == "all"] or ["pf"]:
                for prm in PARAMS:
                    f = folder / f"ens_{run:%Y%m%d}_{typ}_{prm}.grib2"
                    log.info("downloading %s %s %s from %s (%d steps)", run.date(), typ, prm, src, len(steps))
                    c.retrieve(date=run.strftime("%Y-%m-%d"), time=0, stream="enfo", type=typ, step=steps, param=prm,
                               target=str(f))
                    files.append(f)
            return run, files
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.warning("source %s failed: %s", src, e)
    raise RuntimeError(f"could not download the ECMWF ensemble from any source: {last_err}")


def _index(values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    lookup = {round(float(v), 3): i for i, v in enumerate(values)}
    idx = np.array([lookup.get(round(float(w), 3), -1) for w in wanted])
    if (idx < 0).any():
        raise ValueError("the GRIB grid does not contain the bundle's 0.25° grid (different resolution?)")
    return idx


def read(files: list[Path], bundle) -> pd.DataFrame:
    """GRIB messages -> long table (param, member, step, prov, value) of population-weighted province means."""
    import eccodes

    rows = []
    cache: dict = {}
    for f in files:
        fparam = next((v for k, v in PARAMS.items() if Path(f).stem.endswith("_" + k)), None)
        with open(f, "rb") as fh:
            while True:
                gid = eccodes.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                try:
                    short = eccodes.codes_get(gid, "shortName")
                    member = int(eccodes.codes_get(gid, "number")) if eccodes.codes_is_defined(gid, "number") else 0
                    step = int(eccodes.codes_get(gid, "endStep"))
                    key = tuple(eccodes.codes_get(gid, k) for k in ("Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                                                                     "longitudeOfFirstGridPointInDegrees",
                                                                     "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees",
                                                                     "jScansPositively"))
                    if key not in cache:
                        ni, nj, la0, lo0, di, dj, jpos = key
                        lats = la0 + (np.arange(nj) * dj if jpos else -np.arange(nj) * dj)
                        lons = lo0 + np.arange(ni) * di
                        lons = np.where(lons >= 180, lons - 360, lons)
                        cache[key] = (_index(lats, bundle.lat), _index(lons, bundle.lon), nj, ni)
                    li, lo, nj, ni = cache[key]
                    vals = eccodes.codes_get_values(gid).reshape(nj, ni)
                    if eccodes.codes_is_defined(gid, "missingValue"):
                        mv = eccodes.codes_get(gid, "missingValue")
                        vals = np.where(vals == mv, np.nan, vals)
                    sub = vals[np.ix_(li, lo)].ravel()
                    ok = np.isfinite(sub)
                    num = bundle.W @ np.where(ok, sub, 0.0)
                    den = bundle.W @ ok.astype(float)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        pv = num / den
                    for p, v in zip(bundle.w_provs, pv):
                        rows.append((fparam or PARAMS.get(short, short), member, step, p, float(v)))
                finally:
                    eccodes.codes_release(gid)
    return pd.DataFrame(rows, columns=["param", "member", "step", "prov", "value"])


def aggregate(raw: pd.DataFrame, run: pd.Timestamp, bundle) -> pd.DataFrame:
    """Province x member x local day: tmean (mean of 6-hourly 2t), tmax (max of the 6-h maxima), lead >= 1."""
    out = []
    for p, g in raw.groupby("prov"):
        tz = bundle.prov.loc[int(p), "tz"]
        valid = (pd.Timestamp(run) + pd.to_timedelta(g["step"].to_numpy(), unit="h")).tz_localize("UTC").tz_convert(tz)
        ldate = valid.tz_localize(None).normalize()
        init_local = pd.Timestamp(run).tz_localize("UTC").tz_convert(tz).tz_localize(None).normalize()
        g = g.assign(date=ldate, lead=(ldate - init_local).days)
        g = g[g["lead"] >= 1]
        t = g[g["param"] == "t2m"].groupby(["member", "date", "lead"])["value"].agg(["mean", "size"])
        t = t[t["size"] >= 3]["mean"].rename("tmean") - 273.15
        x = g[g["param"] == "tmax6"].groupby(["member", "date", "lead"])["value"].max().rename("tmax") - 273.15
        d = pd.concat([t, x], axis=1).reset_index()
        d["prov"] = int(p)
        out.append(d)
    e = pd.concat(out, ignore_index=True)
    e["origin"] = pd.Timestamp(run).normalize()
    e = e[e["lead"] <= bundle.max_lead]
    return e[["origin", "member", "prov", "date", "lead", "tmean", "tmax"]].dropna(subset=["tmean"])


def bias_correct(ens: pd.DataFrame, bundle) -> pd.DataFrame:
    """Subtract the mean ensemble error vs ERA5-Land (archived forecasts 2023-2026) by province, lead and month."""
    e = ens.copy()
    for (p, lead, m), idx in e.groupby(["prov", "lead", pd.to_datetime(e["date"]).dt.month]).groups.items():
        for v in ("tmean", "tmax"):
            e.loc[idx, v] = e.loc[idx, v] - bundle.bias_for(int(p), int(lead), int(m), v)
    return e
