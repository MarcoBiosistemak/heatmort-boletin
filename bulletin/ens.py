"""Today's ECMWF ensemble (open data, CC-BY-4.0) -> population-weighted daily values per province and member.

Fields: 2-m temperature (6-hourly samples -> daily mean) and the maximum 2-m temperature (-> daily maximum), which ECMWF
publishes as the maximum of the last 3 hours (mx2t3) up to 144 h and of the last 6 hours (mx2t6) afterwards. The aggregation to local days repeats the one used for the archived (TIGGE) ensembles on which the
model was evaluated: leads >= 1, local civil days of the province, days with at least 3 samples.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("bulletin.ens")
PARAMS = {"2t": "t2m", "mx2t3": "tmax3", "mx2t6": "tmax6"}
LAST_3H = 144
PARTS = 4                                # simultaneous downloads
WAIT = 60                                # seconds without an answer before a web request is given up


def steps_for(max_lead: int) -> list[int]:
    return list(range(24, 24 * (max_lead + 1) + 1, 6))


def requests_for(max_lead: int) -> dict[str, list[int]]:
    """Steps of each field: the 6-hour windows ending at steps_for(), as two 3-hour windows up to 144 h."""
    s = steps_for(max_lead)
    return {"2t": s, "mx2t3": list(range(21, min(s[-1], LAST_3H) + 1, 3)), "mx2t6": [x for x in s if x > LAST_3H]}


def _client(src: str, tries: int, wait: int):
    """Download client that gives up: the package's own defaults are 500 attempts two minutes apart and no time limit."""
    import requests
    from ecmwf.opendata import Client

    if not getattr(requests.Session, "_bulletin_limit", False):         # no web request may wait for more than a minute
        original = requests.Session.request

        def request(self, method, url, **k):
            if k.get("timeout") is None:
                k["timeout"] = WAIT
            return original(self, method, url, **k)
        requests.Session.request, requests.Session._bulletin_limit = request, True
    return Client(source=src, model="ifs", resol="0p25", maximum_retries=tries, retry_after=wait, use_server_retry_after=False)


def download(date: pd.Timestamp | None, folder: Path, max_lead: int, sources=("azure", "aws", "ecmwf"),
             members: str = "pf") -> tuple[pd.Timestamp, list[Path]]:
    """Retrieve the 00 UTC ensemble (latest available if ``date`` is None). Returns (run date, GRIB files)."""
    folder.mkdir(parents=True, exist_ok=True)
    steps = steps_for(max_lead)
    types = [t for t in ("pf", "cf") if t in members.split(",") or members == "all"] or ["pf"]
    last_err = None
    for src in sources:
        try:
            run = pd.Timestamp(date) if date is not None else pd.Timestamp(
                _client(src, 3, 20).latest(time=0, stream="enfo", type="pf", step=max(steps), param="2t"))
            run = run.normalize()
            jobs = [(typ, prm, k, st[k::PARTS]) for typ in types for prm, st in requests_for(max_lead).items() for k in range(PARTS) if st[k::PARTS]]
            log.info("downloading %s from %s: %d parts", run.date(), src, len(jobs))

            def one(job):
                typ, prm, k, st = job
                f = folder / f"ens_{run:%Y%m%d}_{src}_{typ}_{k}_{prm}.grib2"
                t0 = time.time()
                try:
                    _client(src, 4, 20).retrieve(date=run.strftime("%Y-%m-%d"), time=0, stream="enfo", type=typ, step=st, param=prm, target=str(f))
                except Exception as e:  # noqa: BLE001
                    if prm == "2t":
                        raise
                    log.warning("%s not available from %s (%s): maximum temperature incomplete", prm, src, e)
                    f.unlink(missing_ok=True)
                    return None
                log.info("  %s %s part %d of %d: %.0f s", typ, prm, k + 1, PARTS, time.time() - t0)
                return f
            with ThreadPoolExecutor(PARTS) as pool:
                files = [f for f in pool.map(one, jobs) if f is not None]
            return run, files
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.warning("source %s failed: %s", src, e)
    raise RuntimeError(f"could not download the ECMWF ensemble from any source: {last_err}")


def backfill(dates: list[pd.Timestamp], folder: Path, bundle, sources=("aws", "google", "azure"), max_failures: int = 4,
             budget_s: float = 480) -> pd.DataFrame:
    """Daily mean temperature of past days without data (prov, date, tmean, tmax, lead 0), from the first hours (0, 6, 12 and
    18 UTC) of each day's own 00 UTC forecast, kept in the public cloud archives. The most recent days go first. Days that cannot
    be read are left out, and the search stops after ``budget_s`` seconds: the next bulletin looks for the rest."""
    folder.mkdir(parents=True, exist_ok=True)
    out, failures, t0 = [], 0, time.time()
    order = [(s, st, ty) for st, ty in (("oper", "fc"), ("enfo", "cf")) for s in sources]
    for n, d in enumerate(sorted((pd.Timestamp(x).normalize() for x in dates), reverse=True)):
        got = None
        for way in list(order):
            if time.time() - t0 > budget_s:
                break
            src, stream, typ = way
            f = folder / f"past_{d:%Y%m%d}_{src}_{stream}_2t.grib2"
            try:
                _client(src, 2, 3).retrieve(date=d.strftime("%Y-%m-%d"), time=0, stream=stream, type=typ, step=[0, 6, 12, 18], param="2t",
                                            target=str(f))
                r = read([f], bundle).groupby("prov")["value"].agg(["mean", "size"])
                r = r[r["size"] >= 3]
                if len(r):
                    got = pd.DataFrame({"prov": r.index.astype(int), "date": d, "tmean": r["mean"].to_numpy() - 273.15})
                    order.remove(way)                           # the way that worked goes first for the next day
                    order.insert(0, way)
                    break
            except Exception as e:  # noqa: BLE001
                log.info("past day %s, %s %s: %s", d.date(), src, stream, str(e)[:120])
            finally:
                f.unlink(missing_ok=True)
        if time.time() - t0 > budget_s:
            log.warning("past temperatures: time limit reached; the next bulletin will look for the rest")
            if got is not None:
                out.append(got)
            break
        if got is None:
            failures += 1
            if failures >= max_failures:
                log.warning("past temperatures: stopping after %d days in a row without data", failures)
                break
            continue
        failures = 0
        out.append(got)
        if (n + 1) % 10 == 0:
            log.info("past temperatures: %d of %d days, %.0f s", n + 1, len(dates), time.time() - t0)
    if not out:
        return pd.DataFrame(columns=["prov", "date", "tmean", "tmax", "lead"])
    e = pd.concat(out, ignore_index=True)
    e["tmean"] -= [bundle.bias_for(int(p), 1, int(m), "tmean") for p, m in zip(e["prov"], e["date"].dt.month)]
    log.info("past temperatures: %d of %d days recovered", e["date"].nunique(), len(dates))
    return e.assign(tmax=np.nan, lead=0)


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
        fparam = next((v for k, v in PARAMS.items() if Path(f).stem.endswith("_" + k)), None)      # by file name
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
    three = raw[raw["param"] == "tmax3"]
    if len(three):                                              # two 3-hour windows -> the 6-hour window that the model was evaluated on
        k = three.assign(step=(np.ceil(three["step"] / 6) * 6).astype(int)).groupby(["member", "step", "prov"])["value"].agg(["max", "size"])
        k = k[k["size"] == 2]["max"].rename("value").reset_index().assign(param="tmax6")
        raw = pd.concat([raw[raw["param"] != "tmax3"], k[raw.columns]], ignore_index=True)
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
