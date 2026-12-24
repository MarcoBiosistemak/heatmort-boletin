"""Daily run: download -> forecast -> pages.

    python -m bulletin.run                      # live: latest ECMWF 00 UTC ensemble, MoMo, writes docs/
    python -m bulletin.run --replay 2026-06-18  # test with an archived ensemble in bundle/replay (no downloads)
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import ens as E
from . import momo as M
from . import season as Z
from . import site as S
from .bundle import Bundle
from .model import RATIO_WINDOW, compute

log = logging.getLogger("bulletin")


def base_rates(bundle) -> dict:
    sc = pd.DataFrame(bundle.evaluation.get("scores", []))
    if len(sc):
        q = sc[(sc["model"] == "dlnm_fc") & (sc["lead_group"] == "1-3")]
        for unit in ("Basque Country", "Spain"):
            r = q[q["unit"] == unit]
            if len(r):
                return {p: float(r["base_rate"].iloc[0]) for p in bundle.provs}
    return {p: 0.22 for p in bundle.provs}


def load_temps(bundle, state: Path) -> pd.DataFrame:
    """Best estimate of each past day: ERA5-Land (bundle) where available, else the shortest-lead forecast."""
    h = bundle.history[["prov", "date", "tmean", "tmax"]].dropna(subset=["tmean"]).assign(lead=0)
    f = state / "temps.csv"
    if f.exists():
        s = pd.read_csv(f, parse_dates=["date"])
        h = pd.concat([h, s[["prov", "date", "tmean", "tmax", "lead"]]], ignore_index=True)
    return h.sort_values("lead").drop_duplicates(["prov", "date"], keep="first").sort_values(["prov", "date"])


def missing_days(temps: pd.DataFrame, run: pd.Timestamp, bundle) -> list[pd.Timestamp]:
    """Days up to the run that the forecast needs (delays of the days used to set the recent level) and have no temperature."""
    need = pd.date_range(run - pd.Timedelta(days=RATIO_WINDOW + bundle.L), run)
    have = temps.dropna(subset=["tmean"])
    ok = set.intersection(*[set(have.loc[have["prov"] == p, "date"]) for p in bundle.provs])
    return [d for d in need if d not in ok]


def save_temps(ens: pd.DataFrame, state: Path, keep_days: int = 120, past: pd.DataFrame | None = None) -> None:
    """Store the ensemble-mean forecasts of leads 1-3 as the best estimate of those days (used as lags later)."""
    m = ens[ens["lead"] <= 3].groupby(["prov", "date", "lead"], as_index=False)[["tmean", "tmax"]].mean()
    if past is not None and len(past):
        m = pd.concat([past[["prov", "date", "lead", "tmean", "tmax"]], m], ignore_index=True)
    f = state / "temps.csv"
    if f.exists():
        old = pd.read_csv(f, parse_dates=["date"])
        m = pd.concat([old, m], ignore_index=True)
    m = m.sort_values("lead").drop_duplicates(["prov", "date"], keep="first")
    m = m[m["date"] > m["date"].max() - pd.Timedelta(days=keep_days)].sort_values(["prov", "date"])
    state.mkdir(parents=True, exist_ok=True)
    m.round(3).to_csv(f, index=False)


def write_site(out: Path, bundle, b, z, info, stem: str, demo: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").touch()
    sub = out / ("demo" if demo else "archive")
    sub.mkdir(parents=True, exist_ok=True)
    rates = base_rates(bundle)
    for lang in ("es", "en"):
        (sub / f"{stem}.{lang}.html").write_text(S.page(b, z, info, lang, rates, demo, data_prefix="../data/"), encoding="utf-8")
    data = out / "data"
    data.mkdir(exist_ok=True)
    if not demo or not (out / "data" / "latest_provinces.csv").exists():
        b.round(3).to_csv(data / "latest_provinces.csv", index=False)
        z.round(3).to_csv(data / "latest_zones.csv", index=False)
        S.write_json(data / "latest.json", {"origin": stem, "demo": demo, "status": {str(k): v for k, v in info.items()},
                                            "model": bundle.meta})
        for lang, name in (("es", "index.html"), ("en", "en.html")):
            (out / name).write_text(S.page(b, z, info, lang, rates, demo), encoding="utf-8")
    hist = data / "history"
    hist.mkdir(exist_ok=True)
    b.round(3).to_csv(hist / f"{stem}{'_demo' if demo else ''}_provinces.csv", index=False)
    z.round(3).to_csv(hist / f"{stem}{'_demo' if demo else ''}_zones.csv", index=False)
    (out / "about.html").write_text(S.about(bundle, "es"), encoding="utf-8")
    (out / "about.en.html").write_text(S.about(bundle, "en"), encoding="utf-8")
    (out / "archive.html").write_text(S.archive_page(out), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="bundle")
    ap.add_argument("--state", default="state")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--date", default=None, help="ECMWF run date (default: latest available)")
    ap.add_argument("--replay", default=None, help="archived date in bundle/replay (test without downloads)")
    ap.add_argument("--members", default="pf", help="pf (50 perturbed) | pf,cf")
    ap.add_argument("--skip-momo", action="store_true", help="use the cached MoMo file only")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    bundle = Bundle(a.bundle)
    state, out = Path(a.state), Path(a.out)
    rng = np.random.default_rng(a.seed)

    if a.replay:
        d = pd.Timestamp(a.replay)
        rd = Path(a.bundle) / "replay"
        ef, of = rd / f"ens_{d:%Y%m%d}.csv.gz", rd / f"obs_{d:%Y%m%d}.csv.gz"
        if not ef.exists():
            avail = sorted(p.name[4:12] for p in rd.glob("ens_*.csv.gz"))
            log.error("no archived ensemble for %s; available: %s", d.date(), avail)
            return 2
        ens = pd.read_csv(ef, parse_dates=["origin", "date"])
        ens = E.bias_correct(ens, bundle)
        obs = pd.read_csv(of, parse_dates=["date"])
        temps = obs[obs["date"] <= d]
        deaths = obs[obs["date"] <= d][["prov", "date", "deaths", "base"]]
        after = obs[obs["date"] > d][["prov", "date", "deaths"]]
        future_base = obs[obs["date"] > d][["prov", "date", "base"]]
        b, z, info = compute(bundle, d, ens, temps, pd.concat([deaths, future_base]), rng, skip_days=0, observed_after=after)
        write_site(out, bundle, b, z, info, f"{d:%Y-%m-%d}", demo=True)
        log.info("replay %s written to %s/demo", d.date(), out)
        return 0

    tmp = Path(tempfile.mkdtemp(prefix="ens_"))
    try:
        run, files = E.download(pd.Timestamp(a.date) if a.date else None, tmp, bundle.max_lead, members=a.members)
        raw = E.read(files, bundle)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ens = E.bias_correct(E.aggregate(raw, run, bundle), bundle)
    log.info("ensemble %s: %d members, provinces %s", run.date(), ens["member"].nunique(), sorted(ens["prov"].unique()))
    cache = state / "momo.csv"
    full = None
    deaths = pd.DataFrame(columns=["prov", "date", "deaths", "base"])
    if not a.skip_momo:
        try:
            f = M.download(Path(tempfile.mkdtemp(prefix="momo_")))
            full = M.parse(f, bundle)
            deaths = M.update_cache(full, cache)
        except Exception as e:  # noqa: BLE001
            log.warning("MoMo unavailable today (%s); using the cached copy", e)
    if not len(deaths) and cache.exists():
        deaths = pd.read_csv(cache, parse_dates=["date"])
    hist = bundle.history[["prov", "date", "deaths", "base"]]
    deaths = pd.concat([hist[~hist.set_index(["prov", "date"]).index.isin(deaths.set_index(["prov", "date"]).index)], deaths])
    temps, past = load_temps(bundle, state), None
    gap = missing_days(temps, run, bundle)
    if gap:
        log.info("%d recent days without temperature: looking for them in the archives", len(gap))
        tmp = Path(tempfile.mkdtemp(prefix="past_"))
        try:
            past = E.backfill(gap, tmp, bundle)
            temps = pd.concat([past, temps], ignore_index=True).sort_values("lead", kind="stable").drop_duplicates(["prov", "date"], keep="first")
        except Exception as e:  # noqa: BLE001
            log.warning("past temperatures not available (%s): the last known value is used", e)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    season = Z.load(full, bundle, base_rates(bundle), state / "thresholds.csv")
    b, z, info = compute(bundle, run, ens, temps, deaths, rng, season=season)
    save_temps(ens, state, past=past)
    write_site(out, bundle, b, z, info, f"{run:%Y-%m-%d}", demo=False)
    log.info("bulletin %s written to %s", run.date(), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
