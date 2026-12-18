"""Recent daily deaths and MoMo's expected deaths by province (ISCIII, public CSV).

Observed deaths in MoMo are corrected for notification delay and revised for some weeks; the most recent days are
the least certain, so the last ``skip_days`` are not used.
"""
from __future__ import annotations

import gzip
import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd

log = logging.getLogger("bulletin.momo")
URLS = ["https://momo.isciii.es/public/momo/data"]
PANEL = "https://momo.isciii.es/panel_momo/"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def _discover(session) -> list[str]:
    try:
        r = session.get(PANEL, timeout=60)
        if not r.ok:
            return []
        from urllib.parse import urljoin
        return [urljoin(r.url, m) for m in re.findall(r"href=[\"']([^\"']*(?:data|csv)[^\"']*)[\"']", r.text, flags=re.I)]
    except Exception:  # noqa: BLE001
        return []


def download(folder: Path) -> Path:
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "momo_raw.csv"
    s = requests.Session()
    for u in URLS + _discover(s):
        try:
            log.info("MoMo: trying %s", u)
            with s.get(u, timeout=600, stream=True) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            with open(dest, "rb") as fh:
                head = fh.read(2)
            if head == b"\x1f\x8b":
                gz = dest.with_suffix(".csv.gz")
                dest.rename(gz)
                with gzip.open(gz, "rb") as fi, open(dest, "wb") as fo:
                    fo.write(fi.read())
                gz.unlink()
            with open(dest, encoding="utf-8", errors="replace") as fh:
                if "defunciones_observadas" in fh.readline():
                    return dest
            log.warning("MoMo: %s did not return the expected CSV", u)
        except Exception as e:  # noqa: BLE001
            log.warning("MoMo: %s failed: %s", u, e)
    raise RuntimeError("MoMo download failed")


def parse(path: Path, bundle) -> pd.DataFrame:
    """Province, all sexes, all ages: date, deaths (observed, delay-corrected), base (MoMo expected)."""
    names = {_norm(n): p for p, n in bundle.prov["name"].items()}
    for p, n in bundle.prov["name"].items():
        for part in re.split(r"[/ -]", str(n)):
            if len(part) > 3:
                names.setdefault(_norm(part), p)
    out = []
    for ch in pd.read_csv(path, dtype=str, chunksize=1_000_000, keep_default_na=False, na_values=[""]):
        ch.columns = [c.strip().strip('"') for c in ch.columns]
        ch = ch[ch["ambito"].str.lower() == "provincia"]
        sex = (ch["cod_sexo"].fillna("") + " " + ch["nombre_sexo"].fillna("")).str.lower()
        ch = ch[~sex.str.contains("mujer|hombre")]
        age = ch["cod_gedad"].fillna("").str.strip().str.lower()
        ch = ch[age.isin(["all", "todos", "total", "todas", ""])]
        if not len(ch):
            continue
        code = pd.to_numeric(ch["cod_ine_ambito"], errors="coerce")
        byname = ch["nombre_ambito"].map(lambda s: names.get(_norm(s)))
        prov = code.where(code.isin(bundle.provs), byname)
        ch = ch.assign(prov=prov)[prov.notna()]
        out.append(pd.DataFrame({"prov": ch["prov"].astype(int), "date": pd.to_datetime(ch["fecha_defuncion"]),
                                 "deaths": pd.to_numeric(ch["defunciones_observadas"], errors="coerce"),
                                 "base": pd.to_numeric(ch["defunciones_estimadas_base"], errors="coerce")}))
    if not out:
        raise RuntimeError("MoMo CSV had no province rows for the bundle's provinces")
    d = pd.concat(out).groupby(["prov", "date"], as_index=False)[["deaths", "base"]].sum(min_count=1)
    return d.sort_values(["prov", "date"])


def update_cache(new: pd.DataFrame, cache: Path, keep_days: int = 400) -> pd.DataFrame:
    if cache.exists():
        old = pd.read_csv(cache, parse_dates=["date"])
        new = pd.concat([old[~old.set_index(["prov", "date"]).index.isin(new.set_index(["prov", "date"]).index)], new])
    new = new[new["date"] > new["date"].max() - pd.Timedelta(days=keep_days)].sort_values(["prov", "date"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    new.round(3).to_csv(cache, index=False)
    return new
