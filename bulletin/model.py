"""The DLNM forecaster of the paper, evaluated from the bundle's tables (same steps as heatmort.forecast.bulletin).

For province p, issue date t and lead h (target day d = t + h), for every ensemble member:
  lag temperatures x_{d-l}, l = 0..21: forecast (lead h-l) where l < h, otherwise the recent observed/estimated value;
  mu = exp(eta0(d) + C + sum_l G_l(x_{d-l})) * r,   r = observed / predicted deaths over the last 28 days (0.5-2);
  deaths ~ negative binomial(mu, dispersion phi), mixed over members;
  P(high-mortality day) = P(deaths > expected(d) + q75 of the 2015-2019 excess at that time of the year), corrected with past summers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

RATIO_WINDOW = 28


def _series(df: pd.DataFrame, p: int, col: str, dates: pd.DatetimeIndex) -> np.ndarray:
    s = df[df["prov"] == p].drop_duplicates("date", keep="last").set_index("date")[col] if len(df) else pd.Series(dtype=float)
    return s.reindex(dates).to_numpy(float)


def compute(bundle, origin: pd.Timestamp, ens: pd.DataFrame, temps: pd.DataFrame, deaths: pd.DataFrame,
            rng: np.random.Generator, skip_days: int = 3, observed_after: pd.DataFrame | None = None,
            season: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """temps: prov, date, tmean, tmax (observed or best estimate up to the origin); deaths: prov, date, deaths, base.
    season: threshold and usual rate of a high-mortality day by province and month (bulletin.season); default: the bundle's."""
    st = {} if season is None else {(int(r.prov), int(r.month)): (float(r.thr), float(r.rate)) for r in season.itertuples()}
    origin = pd.Timestamp(origin).normalize()
    L, H = bundle.L, bundle.max_lead
    leads = list(range(1, H + 1))
    past = pd.date_range(origin - pd.Timedelta(days=RATIO_WINDOW + L + 40), origin)
    rows, zrows, info = [], [], {}
    for p in bundle.provs:
        e = ens[ens["prov"] == p]
        if not len(e):
            continue
        pr = bundle.prov.loc[p]
        x = pd.Series(_series(temps, p, "tmean", past), index=past)
        n_filled = int(x.iloc[-(L + 1):].isna().sum())
        last_obs = x.last_valid_index()
        xf = x.ffill().bfill()
        if xf.isna().all():
            xf[:] = float(bundle.history.loc[bundle.history["prov"] == p, "tmean"].mean())
        # re-levelling ratio over the last 28 days with deaths
        y = pd.Series(_series(deaths, p, "deaths", past), index=past)
        if skip_days:
            y.iloc[-skip_days:] = np.nan
        lagm = np.column_stack([xf.shift(l).to_numpy() for l in range(L + 1)])
        okrow = np.isfinite(lagm).all(axis=1)
        mu_past = np.full(len(past), np.nan)
        eta0_past = bundle.base(p, past, "eta0")
        mu_past[okrow] = np.exp(eta0_past[okrow] + bundle.eta_cb(p, lagm[okrow]))
        win = slice(len(past) - RATIO_WINDOW, len(past))
        yy, mm = y.to_numpy()[win], mu_past[win]
        ok = np.isfinite(yy) & np.isfinite(mm)
        ratio = float(np.clip(yy[ok].sum() / mm[ok].sum(), 0.5, 2.0)) if ok.sum() >= RATIO_WINDOW // 2 else 1.0
        recent = float(np.nanmean(yy[ok])) if ok.any() else float(pr["deaths_per_day"])
        # expected deaths: MoMo's own when published, else the seasonal climatology rescaled to MoMo's recent level
        bpast = _series(deaths, p, "base", past)
        cpast = bundle.base(p, past, "mu_clim")
        okb = np.isfinite(bpast) & np.isfinite(cpast) & (cpast > 0)
        cal = float(np.median(bpast[okb][-60:] / cpast[okb][-60:])) if okb.sum() >= 14 else 1.0
        info[p] = {"ratio": ratio, "lags_filled": n_filled, "last_temperature": None if last_obs is None else str(last_obs.date()),
                   "last_deaths": None if not y.notna().any() else str(y.last_valid_index().date()), "expected_scale": cal}
        members = np.sort(e["member"].unique())
        A = {v: e.pivot_table(index="member", columns="lead", values=v).reindex(index=members, columns=leads).to_numpy(float)
             for v in ("tmean", "tmax")}
        xs_obs = xf.to_numpy()
        tpos = len(past) - 1
        mmt = float(pr["mmt"])
        phi = float(pr["phi"])
        z = bundle.zones[bundle.zones["prov"] == p] if len(bundle.zones) else pd.DataFrame()
        for h in leads:
            d = origin + pd.Timedelta(days=h)
            thr, usual = st.get((p, d.month), (float(pr["thr_high"]), np.nan))
            lag = np.empty((len(members), L + 1))
            for l in range(L + 1):
                if l < h:
                    lag[:, l] = A["tmean"][:, h - l - 1]
                else:
                    lag[:, l] = xs_obs[tpos - (l - h)]
            for i in range(len(members)):                       # members missing a lead: nearest available value
                if np.isnan(lag[i]).any():
                    lag[i] = pd.Series(lag[i]).bfill().ffill().to_numpy()
            good = np.isfinite(lag).all(axis=1)
            if not good.any():
                continue
            lag = lag[good]
            eta0 = bundle.base(p, pd.DatetimeIndex([d]), "eta0")[0]
            mus = np.exp(eta0 + bundle.eta_cb(p, lag)) * ratio
            k = max(1, 2000 // len(mus))
            if phi > 1.0001:
                size = mus / (phi - 1.0)
                samp = rng.negative_binomial(np.repeat(size, k), np.repeat(size / (size + mus), k))
            else:
                samp = rng.poisson(np.repeat(mus, k))
            base_d = _series(deaths, p, "base", pd.DatetimeIndex([d]))[0]
            if not np.isfinite(base_d):
                base_d = bundle.base(p, pd.DatetimeIndex([d]), "mu_clim")[0] * cal
            an = (1 - np.exp(-bundle.heat_lp(p, lag[:, 0]))) * recent
            cold = np.where(lag[:, 0] < mmt, 1 - np.exp(-np.maximum(bundle.cum_lp(p, lag[:, 0]), 0)), 0.0) * recent
            tm = A["tmax"][good, h - 1]
            p_raw = float((samp > base_d + thr).mean()) if np.isfinite(thr) else np.nan
            hastm = bool(np.isfinite(tm).any())
            q = lambda v, k_: float(np.nanpercentile(v, k_)) if np.isfinite(v).any() else np.nan  # noqa: E731
            obs_d = np.nan
            if observed_after is not None:
                obs_d = _series(observed_after, p, "deaths", pd.DatetimeIndex([d]))[0]
            rows.append({"origin": origin, "prov": p, "province": pr["name"], "lead": h, "date": d,
                         "tmax_med": q(tm, 50), "tmax_p10": q(tm, 10), "tmax_p90": q(tm, 90), "tmean_med": q(lag[:, 0], 50),
                         "tmean_p10": q(lag[:, 0], 10), "tmean_p90": q(lag[:, 0], 90),
                         "deaths_mean": float(mus.mean()), "deaths_p10": float(np.percentile(samp, 10)),
                         "deaths_p90": float(np.percentile(samp, 90)), "expected": float(base_d),
                         "p_high": bundle.corrected(p_raw, h), "p_raw": p_raw,
                         "p_usual": usual, "thr_high": thr, "cold_an_med": float(np.median(cold)), "heat_an_med": float(np.median(an)), "heat_an_p90": float(np.percentile(an, 90)),
                         "deaths_obs": float(obs_d), "members": int(good.sum()), "lags_filled": n_filled})
            for r in z.itertuples():
                mz = r.a + r.b * tm
                zr = {"origin": origin, "prov": p, "lead": h, "date": d, "zone_code": int(r.zone_code), "zone_name": r.zone_name,
                      "tmax_med": q(mz, 50), "tmax_p10": q(mz, 10), "tmax_p90": q(mz, 90)}
                for kk in ("official", "prealert", "alert"):
                    c = float(getattr(r, kk)) if hasattr(r, kk) else np.nan
                    zr[f"thr_{kk}"] = c
                    zr[f"p_{kk}"] = float(np.nanmean(1 - norm.cdf((c - mz) / max(float(r.resid_sd), 0.3)))) if np.isfinite(c) and hastm else np.nan
                zrows.append(zr)
    return pd.DataFrame(rows), pd.DataFrame(zrows), info
