"""Static HTML pages of the bulletin (Spanish and English), with inline SVG charts and no external resources."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

T = {
    "es": {
        "title": "Boletín experimental de temperatura y mortalidad", "sub": "País Vasco y provincias seleccionadas · predicción a 10 días",
        "issued": "Emitido", "weather": "Predicción meteorológica: ECMWF ENS (00 UTC)", "other": "English",
        "other_href": "en.html", "about": "Qué es y cómo leerlo", "about_href": "about.html", "archive": "Archivo",
        "archive_href": "archive.html", "data": "Datos (CSV)",
        "warn": "Prototipo de investigación. <b>No es un aviso oficial.</b> Para avisos y recomendaciones consulte "
                "<a href='https://www.euskalmet.euskadi.eus'>Euskalmet</a>, <a href='https://www.aemet.es'>AEMET</a> y "
                "<a href='https://www.euskadi.eus'>Gobierno Vasco</a>.",
        "phigh": "Probabilidad de un día de alta mortalidad", "usual": "lo habitual en esta época",
        "levels": ["habitual", "elevada", "alta", "muy alta"],
        "deaths": "Defunciones diarias previstas (todas las causas)", "pred": "previstas (banda: 80%)", "exp": "esperadas (MoMo)",
        "obs": "observadas", "tmax": "Temperatura máxima donde vive la población (°C)", "tmean": "Temperatura media del día donde vive la población (°C)",
        "zones": "Zonas de aviso: probabilidad de superar cada umbral de temperatura máxima",
        "zone": "Zona", "fc": "T. máx. prevista", "official": "Umbral oficial", "prealert": "Prealerta (riesgo ×1,2)",
        "alert": "Alerta (riesgo ×1,4)", "an": "Defunciones asociadas al calor (mediana)",
        "cold": "Defunciones asociadas al frío (mediana; estimación menos segura, probablemente alta)",
        "status": "Estado de los datos", "ratio": "nivel reciente de mortalidad (obs./prev.)", "filled": "días de temperatura reciente estimados",
        "last_t": "última temperatura", "last_d": "últimas defunciones", "season": "Las predicciones se han evaluado con pronósticos archivados solo de junio a septiembre. El resto del año el boletín está sin evaluar: el modelo incluye el efecto del frío, pero no la gripe ni otras epidemias de invierno.",
        "demo": "Reproducción con datos archivados (prueba): las defunciones observadas se muestran para comparar.",
        "credits": "Datos: ECMWF Open Data (CC-BY-4.0); defunciones y esperadas: MoMo, Instituto de Salud Carlos III; "
                   "temperatura y población: Copernicus ERA5-Land, Eurostat Censo 2021; zonas: AEMET, Ministerio de Sanidad. "
                   "Modelo y elaboración: Biosistemak. Contiene datos modificados de ECMWF.",
        "dow": ["lu", "ma", "mi", "ju", "vi", "sá", "do"],
    },
    "en": {
        "title": "Experimental bulletin of temperature and mortality", "sub": "Basque Country and selected provinces · 10-day forecast",
        "issued": "Issued", "weather": "Weather forecast: ECMWF ENS (00 UTC)", "other": "Español", "other_href": "index.html",
        "about": "What this is and how to read it", "about_href": "about.en.html", "archive": "Archive",
        "archive_href": "archive.html", "data": "Data (CSV)",
        "warn": "Research prototype. <b>Not an official warning.</b> For warnings and advice see "
                "<a href='https://www.euskalmet.euskadi.eus'>Euskalmet</a>, <a href='https://www.aemet.es'>AEMET</a> and "
                "<a href='https://www.euskadi.eus'>Basque Government</a>.",
        "phigh": "Probability of a high-mortality day", "usual": "usual at this time of the year",
        "levels": ["usual", "raised", "high", "very high"],
        "deaths": "Predicted daily deaths (all causes)", "pred": "predicted (band: 80%)", "exp": "expected (MoMo)", "obs": "observed",
        "tmax": "Maximum temperature where people live (°C)", "tmean": "Mean temperature of the day where people live (°C)",
        "zones": "Alert zones: probability of exceeding each maximum-temperature threshold",
        "zone": "Zone", "fc": "Forecast max.", "official": "Official threshold", "prealert": "Pre-alert (risk ×1.2)",
        "alert": "Alert (risk ×1.4)", "an": "Deaths associated with heat (median)",
        "cold": "Deaths associated with cold (median; a less certain estimate, probably too high)",
        "status": "Data status", "ratio": "recent mortality level (obs./pred.)", "filled": "recent temperature days estimated",
        "last_t": "last temperature", "last_d": "last deaths", "season": "The forecasts were evaluated with archived weather forecasts for June to September only. For the rest of the year the bulletin has not been evaluated: the model includes the effect of cold, but not influenza or other winter epidemics.",
        "demo": "Replay with archived data (test): observed deaths are shown for comparison.",
        "credits": "Data: ECMWF Open Data (CC-BY-4.0); deaths and expected deaths: MoMo, Instituto de Salud Carlos III; "
                   "temperature and population: Copernicus ERA5-Land, Eurostat Census 2021; zones: AEMET, Ministerio de Sanidad. "
                   "Model and production: Biosistemak. Contains modified ECMWF data.",
        "dow": ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"],
    },
}
CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1f1f1f;background:#fafaf8}
header{background:#fff;border-bottom:1px solid #e4e2dc;padding:16px 24px}
h1{font-size:22px;margin:0}.sub{color:#6b6a66;margin-top:2px}
nav a{margin-right:14px;color:#2a5db0;text-decoration:none;font-size:14px}
main{max-width:1040px;margin:0 auto;padding:12px 18px 40px}
.warn{background:#fff6e6;border:1px solid #f1d199;border-radius:6px;padding:8px 12px;font-size:14px;margin:12px 0}
.info{background:#eef4fb;border:1px solid #c9dcf2;border-radius:6px;padding:8px 12px;font-size:14px;margin:12px 0}
.card{background:#fff;border:1px solid #e4e2dc;border-radius:8px;padding:14px 16px;margin:16px 0}
h2{font-size:19px;margin:0 0 8px}h3{font-size:14px;margin:14px 0 6px;color:#444}
.strip{display:grid;grid-template-columns:repeat(10,1fr);gap:4px}
.day{border-radius:6px;padding:6px 2px;text-align:center;font-size:12px;border:1px solid #e4e2dc}
.day b{display:block;font-size:17px}.lv0{background:#f2f1ed}.lv1{background:#fde9b8}.lv2{background:#f8b98c}.lv3{background:#e46b4a;color:#fff}
.legend{font-size:12px;color:#6b6a66;margin-top:6px}.legend span{display:inline-block;padding:1px 6px;border-radius:4px;margin-right:4px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:760px){.charts{grid-template-columns:1fr}.strip{grid-template-columns:repeat(5,1fr)}}
table{border-collapse:collapse;width:100%;font-size:12.5px}td,th{padding:3px 5px;border-bottom:1px solid #eee;text-align:center}
th{background:#f4f3ef;font-weight:600}td.l,th.l{text-align:left}.p1{background:#fde9b8}.p2{background:#f8b98c}.p3{background:#e46b4a;color:#fff}
.status{font-size:12px;color:#6b6a66}.tw{overflow-x:auto}footer{font-size:12px;color:#6b6a66;max-width:1040px;margin:0 auto;padding:0 18px 30px}
"""


def level(p: float, base: float = 0.22) -> int:
    if not np.isfinite(p) or p < 1.5 * base:
        return 0
    if p < 2.2 * base:
        return 1
    if p < 2.9 * base:
        return 2
    return 3


def _svg_band(dates, lo, mid, hi, color, extra=None, ylab="", w=480, h=190) -> str:
    """Line with a band; extra: list of (values, style) series (dashed line or dots)."""
    n = len(dates)
    vals = [v for v in np.concatenate([lo, hi] + [np.asarray(e[0], float) for e in (extra or [])]) if np.isfinite(v)]
    if not vals:
        return ""
    y0, y1 = min(vals), max(vals)
    pad = (y1 - y0) * 0.12 + 1e-6
    y0, y1 = y0 - pad, y1 + pad
    L, R, Tp, B = 38, 22, 8, 24
    X = lambda i: L + (w - L - R) * (i / max(n - 1, 1))  # noqa: E731
    Y = lambda v: Tp + (h - Tp - B) * (1 - (v - y0) / (y1 - y0))  # noqa: E731
    s = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='{html.escape(ylab)}'>"]
    for t in np.linspace(y0, y1, 5)[1:-1]:
        s.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='#eee'/>"
                 f"<text x='{L - 4}' y='{Y(t) + 4:.1f}' font-size='10' text-anchor='end' fill='#777'>{t:.{1 if y1 - y0 < 6 else 0}f}</text>")
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(hi)) + " " + " ".join(
        f"{X(i):.1f},{Y(v):.1f}" for i, v in reversed(list(enumerate(lo))))
    s.append(f"<polygon points='{pts}' fill='{color}' opacity='0.22'/>")
    s.append("<polyline fill='none' stroke='%s' stroke-width='2' points='%s'/>" % (color, " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(mid))))
    for vals_, style in extra or []:
        vals_ = np.asarray(vals_, float)
        if style == "dash":
            s.append("<polyline fill='none' stroke='#555' stroke-dasharray='4 3' stroke-width='1.3' points='%s'/>" %
                     " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals_) if np.isfinite(v)))
        else:
            s += [f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='3' fill='#111'/>" for i, v in enumerate(vals_) if np.isfinite(v)]
    for i, d in enumerate(dates):
        s.append(f"<text x='{X(i):.1f}' y='{h - 8}' font-size='10' text-anchor='middle' fill='#777'>{d:%d/%m}</text>")
    s.append("</svg>")
    return "".join(s)


def _pcell(v):
    if not np.isfinite(v):
        return "<td>–</td>"
    cls = "p3" if v >= 0.7 else "p2" if v >= 0.4 else "p1" if v >= 0.15 else ""
    return f"<td class='{cls}'>{100 * v:.0f}%</td>"


def page(b: pd.DataFrame, z: pd.DataFrame, info: dict, lang: str, base_rate: dict, demo: bool = False,
         data_prefix: str = "data/") -> str:
    t = T[lang]
    origin = pd.Timestamp(b["origin"].iloc[0])
    out = [f"<!doctype html><html lang='{lang}'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{t['title']} · {origin:%Y-%m-%d}</title><style>{CSS}</style></head><body><header>"
           f"<h1>{t['title']}</h1><div class='sub'>{t['sub']} · {t['issued']} <b>{origin:%d/%m/%Y}</b> · {t['weather']}</div>"
           f"<nav><a href='{t['about_href']}'>{t['about']}</a><a href='{t['archive_href']}'>{t['archive']}</a>"
           f"<a href='{data_prefix}latest_provinces.csv'>{t['data']}</a><a href='{t['other_href']}'>{t['other']}</a></nav></header><main>"
           f"<div class='warn'>{t['warn']}</div>"]
    if demo:
        out.append(f"<div class='info'>{t['demo']}</div>")
    if not set(pd.to_datetime(b["date"]).dt.month) <= {6, 7, 8, 9}:
        out.append(f"<div class='info'>{t['season']}</div>")
    for p, g in b.groupby("prov", sort=False):
        g = g.sort_values("lead")
        usual = g["p_usual"].to_numpy(float) if "p_usual" in g else np.full(len(g), np.nan)
        usual = np.where(np.isfinite(usual), usual, base_rate.get(int(p), 0.22))
        br = float(usual.mean())
        summer = bool(set(pd.to_datetime(g["date"]).dt.month) & {5, 6, 7, 8, 9})
        out.append(f"<section class='card'><h2>{html.escape(str(g['province'].iloc[0]))}</h2>")
        out.append(f"<h3>{t['phigh']} <span class='status'>({t['usual']}: {100 * br:.0f}%)</span></h3><div class='strip'>")
        for r, u in zip(g.itertuples(), usual):
            lv = level(r.p_high, u)
            out.append(f"<div class='day lv{lv}'>{t['dow'][r.date.dayofweek]} {r.date:%d/%m}<b>{100 * r.p_high:.0f}%</b>{t['levels'][lv]}</div>")
        out.append("</div><div class='legend'>" + "".join(
            f"<span class='lv{i}'>{t['levels'][i]}</span>" for i in range(4)) + "</div>")
        dates = list(g["date"])
        dch = _svg_band(dates, g["deaths_p10"].to_numpy(), g["deaths_mean"].to_numpy(), g["deaths_p90"].to_numpy(), "#2a78d6",
                        [(g["expected"].to_numpy(), "dash")] + ([(g["deaths_obs"].to_numpy(), "dots")] if g["deaths_obs"].notna().any() else []),
                        t["deaths"])
        tv, tc = ("tmax", "#eb6834") if summer or "tmean_p10" not in g else ("tmean", "#1a7f8e")     # cold acts through the mean of the day
        tch = _svg_band(dates, g[f"{tv}_p10"].to_numpy(), g[f"{tv}_med"].to_numpy(), g[f"{tv}_p90"].to_numpy(), tc, None, t[tv])
        leg = f"<div class='legend'>— {t['pred']} · - - {t['exp']}" + (f" · ● {t['obs']}" if g["deaths_obs"].notna().any() else "") + "</div>"
        out.append(f"<div class='charts'><div><h3>{t['deaths']}</h3>{dch}{leg}</div><div><h3>{t[tv]}</h3>{tch}</div></div>")
        for col, lab in (("heat_an_med", "an"), ("cold_an_med", "cold")):
            if col in g and (g[col] >= 0.05).any():
                out.append(f"<div class='status'>{t[lab]}: " + ", ".join(f"{r.date:%d/%m} {getattr(r, col):.1f}" for r in g.itertuples()) + "</div>")
        zz = z[z["prov"] == p] if len(z) else pd.DataFrame()
        if len(zz) and not summer and not (zz[[c for c in ("p_official", "p_prealert") if c in zz]].max().max() >= 0.05):
            zz = pd.DataFrame()                                 # heat thresholds: only shown when they can be reached
        if len(zz):
            out.append(f"<h3>{t['zones']}</h3><div class='tw'><table><tr><th class='l'>{t['zone']}</th><th class='l'></th>" +
                       "".join(f"<th>{d:%d/%m}</th>" for d in dates) + "</tr>")
            for code, q in zz.groupby("zone_code", sort=False):
                q = q.set_index("date").reindex(dates)
                nm = html.escape(str(q["zone_name"].dropna().iloc[0]))
                out.append(f"<tr><td class='l' rowspan='3'><b>{nm}</b></td><td class='l'>{t['fc']}</td>" +
                           "".join(f"<td>{v:.0f}°</td>" if np.isfinite(v) else "<td>–</td>" for v in q["tmax_med"]) + "</tr>")
                for k in ("prealert", "official"):
                    c = q[f"thr_{k}"].dropna()
                    lab = f"{t[k]} ≥ {c.iloc[0]:.1f}°" if len(c) else t[k]
                    out.append(f"<tr><td class='l'>{lab}</td>" + "".join(_pcell(v) for v in q[f"p_{k}"]) + "</tr>")
            out.append("</table></div>")
        s = info.get(int(p), {})
        out.append(f"<p class='status'>{t['status']}: {t['ratio']} {s.get('ratio', float('nan')):.2f} · {t['filled']} "
                   f"{s.get('lags_filled', '–')} · {t['last_t']} {s.get('last_temperature') or '–'} · {t['last_d']} "
                   f"{s.get('last_deaths') or '–'}</p></section>")
    out.append(f"</main><footer>{t['credits']}</footer></body></html>")
    return "".join(out)


def about(bundle, lang: str) -> str:
    ev = bundle.evaluation
    rel = pd.DataFrame(ev.get("reliability", []))
    rows = ""
    if len(rel):
        r = rel[(rel["unit"] == "Basque Country") & (rel["lead_group"] == "1-3")]
        for x in r.itertuples():
            rows += (f"<tr><td>{100 * x.bin_lo:.0f}–{100 * x.bin_hi:.0f}%</td><td>{x.n}</td><td>{100 * x.p_mean:.0f}%</td>"
                     f"<td>{100 * x.obs_freq:.0f}% ({100 * x.obs_lo:.0f}–{100 * x.obs_hi:.0f}%)</td></tr>")
    cal = bundle.calibration.get("reliability_basque_1_3", [])
    if cal:                                                     # the corrected probabilities, the ones shown
        rows = "".join(f"<tr><td>{100 * x['bin_lo']:.0f}{'–%d%%' % round(100 * x['bin_hi']) if x['bin_hi'] < 1 else '% +'}</td><td>{x['n']}</td>"
                       f"<td>{100 * x['p_mean']:.0f}%</td><td>{100 * x['obs_freq']:.0f}% ({100 * x['obs_lo']:.0f}–{100 * x['obs_hi']:.0f}%)</td></tr>"
                       for x in cal)
    sc = pd.DataFrame(ev.get("scores", []))
    auc = ""
    if len(sc):
        q = sc[(sc["unit"] == "Basque Country") & (sc["lead_group"] == "1-3")].set_index("model")
        if "dlnm_fc" in q.index:
            auc = f"{q.loc['dlnm_fc', 'auc']:.2f}" + (f" ({q.loc['clim', 'auc']:.2f})" if "clim" in q.index else "")
    years = ", ".join(map(str, bundle.meta.get("train_years", [])))
    if lang == "es":
        body = f"""
<h2>Qué es</h2><p>Cada mañana, este boletín combina la predicción por conjuntos del Centro Europeo (ECMWF, 50
escenarios meteorológicos) con un modelo estadístico de la relación entre temperatura y mortalidad diaria en cada provincia (modelo
de retardos distribuidos no lineal en dos etapas, ajustado con las defunciones de MoMo de {years}). Para cada uno de los próximos 10
días da: la temperatura máxima prevista donde vive la población, el número previsto de defunciones (todas las causas) frente al
esperado por MoMo, y la <b>probabilidad de un día de alta mortalidad</b>.</p>
<h2>Cómo leer la probabilidad</h2><p>Un <b>día de alta mortalidad</b> es aquel cuyo exceso de defunciones sobre lo esperado está en el
cuarto superior de los días de 2015–2019 de la misma época del año. Por definición, lo es aproximadamente 1 de cada 4–5 días; la
probabilidad habitual en cada época aparece junto al título. Un 50% significa más o menos el doble de lo habitual.</p>
<h2>¿Funciona?</h2><p>Se evaluó con predicciones archivadas de los veranos 2023–2026, emitidas 1–3 días antes, en las tres provincias
vascas (área bajo la curva ROC {auc}; entre paréntesis, la climatología). Cuando el boletín dio una probabilidad dada, ¿con qué frecuencia
ocurrió un día de alta mortalidad?</p>
<table><tr><th>Probabilidad dada</th><th>Predicciones</th><th>Media</th><th>Frecuencia observada (IC 95%)</th></tr>{rows}</table>
<p>Las probabilidades del modelo eran demasiado extremas; las que se muestran están corregidas con esos veranos (en la tabla, cada verano
se corrigió con los otros tres). De junio a septiembre, el boletín acierta mejor la ventana de riesgo que el día exacto, y tiende a
infraestimar la magnitud de las olas de calor más intensas.</p>
<p><b>Fuera de esos meses no se ha evaluado con pronósticos.</b> El modelo está ajustado con todos los días del año e incluye el efecto
del frío, pero no la gripe ni otras epidemias de invierno; el nivel reciente de mortalidad lo recoge solo en parte.</p>
<h2>Zonas de aviso</h2><p>Para cada zona de aviso de AEMET se muestra la probabilidad de superar el umbral oficial del Plan Nacional y un
umbral de <b>prealerta</b>: la temperatura máxima de la zona a partir de la cual el riesgo de muerte de la provincia es un 20% mayor
que en un día de temperatura óptima (estimado con 2015–2019 y comprobado con 2023–2026).</p>
<h2>Limitaciones</h2><p>Es un prototipo de investigación: no sustituye a los avisos oficiales. Las defunciones recientes de MoMo son
provisionales; la temperatura de los últimos días se estima con las primeras horas de cada predicción. El modelo no incluye epidemias,
contaminación ni cambios en los servicios. El número de defunciones asociadas al frío es menos seguro que el del calor.</p>
<h2>Fuentes y licencias</h2><p>{T['es']['credits']}</p>"""
    else:
        body = f"""
<h2>What this is</h2><p>Every morning this bulletin combines the European Centre's ensemble forecast (ECMWF,
50 weather scenarios) with a statistical model of the relationship between temperature and daily mortality in each province (two-stage
distributed lag non-linear model, fitted to MoMo deaths of {years}). For each of the next 10 days it gives the forecast maximum
temperature where people live, the predicted number of deaths (all causes) against MoMo's expected number, and the
<b>probability of a high-mortality day</b>.</p>
<h2>How to read the probability</h2><p>A <b>high-mortality day</b> is a day whose excess deaths over the expected number are in the top
quarter of the days of 2015–2019 at the same time of the year. By definition about one day in four or five qualifies; the usual
probability is shown beside the title. A 50% means about twice the usual rate.</p>
<h2>Does it work?</h2><p>It was evaluated on archived forecasts for the summers of 2023–2026, issued 1–3 days ahead, in the three
Basque provinces (area under the ROC curve {auc}; climatology in brackets). When the bulletin gave a probability, how often did a
high-mortality day follow?</p>
<table><tr><th>Probability given</th><th>Forecasts</th><th>Mean</th><th>Observed frequency (95% CI)</th></tr>{rows}</table>
<p>The model's own probabilities were too extreme; those shown are corrected with these summers (in the table, each summer was corrected
with the other three). From June to September, the bulletin locates the window of risk better than the exact day, and tends to underestimate
the size of the most intense heat waves.</p>
<p><b>Outside those months it has not been evaluated with weather forecasts.</b> The model is fitted to every day of the year and includes
the effect of cold, but not influenza or other winter epidemics; the recent level of mortality only partly reflects them.</p>
<h2>Alert zones</h2><p>For each AEMET alert zone the bulletin gives the probability of exceeding the official threshold of the national
plan and a <b>pre-alert</b> threshold: the zone maximum temperature from which the province's risk of death is 20% higher than on a day
at the optimum temperature (chosen on 2015–2019, tested on 2023–2026).</p>
<h2>Limitations</h2><p>A research prototype; it does not replace official warnings. Recent MoMo deaths are provisional; the temperature
of the last days is estimated from the first hours of each forecast. The model does not include epidemics, pollution or changes in
services. The number of deaths associated with cold is less certain than the number associated with heat.</p>
<h2>Sources and licences</h2><p>{T['en']['credits']}</p>"""
    t = T[lang]
    return (f"<!doctype html><html lang='{lang}'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{t['about']}</title><style>{CSS}</style></head><body><header><h1>{t['title']}</h1>"
            f"<nav><a href='{'index.html' if lang == 'es' else 'en.html'}'>←</a><a href='{'about.en.html' if lang == 'es' else 'about.html'}'>{t['other']}</a></nav>"
            f"</header><main><div class='card'>{body}</div></main></body></html>")


def archive_page(folder: Path) -> str:
    items = sorted((folder / "archive").glob("*.es.html"), reverse=True)
    li = "".join(f"<li><a href='archive/{f.name}'>{f.name[:10]}</a> · <a href='archive/{f.name[:10]}.en.html'>en</a></li>" for f in items)
    demo = sorted((folder / "demo").glob("*.es.html"), reverse=True) if (folder / "demo").exists() else []
    dl = "".join(f"<li><a href='demo/{f.name}'>{f.name[:10]}</a> · <a href='demo/{f.name[:10]}.en.html'>en</a></li>" for f in demo)
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>Archivo / Archive</title><style>{CSS}</style></head><body>"
            f"<header><h1>Archivo / Archive</h1><nav><a href='index.html'>←</a></nav></header><main><div class='card'>"
            f"<h2>Boletines / Bulletins</h2><ul>{li or '<li>–</li>'}</ul>"
            + (f"<h2>Reproducciones de prueba / Test replays</h2><ul>{dl}</ul>" if dl else "") + "</div></main></body></html>")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
