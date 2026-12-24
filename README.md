# Experimental bulletin of temperature and mortality

A daily web page with a 10-day forecast of deaths and of the probability of a high-mortality day for the Basque
provinces (and any other province in the model bundle), with the probability that each AEMET alert zone exceeds
its official heat threshold and a data-driven pre-alert threshold.

It is made by Biosistemak and published automatically with GitHub Actions and GitHub Pages. **It is a research prototype, not an official warning.**

## How it works

Every day of the year at 08:40 UTC a GitHub Actions job:

1. downloads the 00 UTC ECMWF ensemble forecast (open data, CC-BY-4.0: 2-m temperature and maximum
   temperature, 50 members, 10 days) and averages it where people live in each province;
2. downloads the latest daily deaths and expected deaths from MoMo (Instituto de Salud Carlos III);
3. applies the fitted model stored in `bundle/` (exported once a year from the research pipeline
   `heatmort_es`, command `heatmort publish --step export`);
4. writes the pages to `docs/` (served by GitHub Pages) and keeps the recent temperatures in `state/`.

If recent days have no temperature (for example, after a pause), they are read from ECMWF's public archives, because the model needs
the three weeks before each forecast.

Nothing is refitted here; the bundle contains the model as look-up tables. A *high-mortality day* is defined for each time of the year
(`bulletin/season.py`). The forecasts were evaluated for June to September only; the model includes cold, but not winter epidemics.

## Files

| Folder | What |
|---|---|
| `bulletin/` | the code (Python, ~600 lines) |
| `bundle/` | the model, exported from Hyperion (replace it every year) |
| `state/` | rolling history written by the job (temperatures of recent days, MoMo cache) |
| `docs/` | the web site (written by the job) |
| `.github/workflows/bulletin.yml` | the daily schedule |

## Running it yourself

```bash
pip install -r requirements.txt
python -m bulletin.run --replay 2026-06-18   # test with archived data (no downloads), pages in docs/demo/
python -m bulletin.run                       # live bulletin (downloads ~3 GB of GRIB, 5-20 minutes)
```

## Licences and credits

Contains modified ECMWF Open Data (CC-BY-4.0). Deaths and expected deaths: MoMo, Instituto de Salud Carlos III.
Temperature and population: Copernicus ERA5-Land, Eurostat Census 2021. Alert zones: AEMET; thresholds: Ministerio
de Sanidad, Plan Nacional 2026. Model and production: Biosistemak.
