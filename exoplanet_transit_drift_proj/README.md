# Are Exoplanet Transit Predictions Going Stale?

Final project for Emerging Technology. Compares published transit predictions for known exoplanets with recent observations from NASA's TESS telescope.

**Open the report:** [`exoplanet_transit_drift.ipynb`](exoplanet_transit_drift.ipynb)

| File | Purpose |
|---|---|
| `exoplanet_transit_drift.ipynb` | The report |
| `fetch_planets.py` | Downloads the planet list from the NASA Exoplanet Archive to `data/planets.csv` |
| `fetch_tess_inventory.py` | Lists the TESS light curves available for those stars in `data/tess_inventory.csv` |
| `fetch_lightcurves.py` | Downloads chosen TESS light curves and saves them as CSV in `data/lightcurves/` |
| `fetch_ephemerides.py` | Downloads every published prediction (one paper's reference time and period) to `data/published_ephemerides.csv` |
| `fetch_properties.py` | Downloads each system's physical properties to `data/system_properties.csv` |
| `fetch_all_fits.py` | Downloads all 1,865 TESS light curve files (3.4 GB, not uploaded) |
| `measure_transits.py` | Measures the mid-time of every transit and writes `data/transit_times.csv` |
| `score_predictions.py` | Compares each published prediction with the measured times (`data/prediction_tests.csv`) and fits a new prediction per planet (`data/refit_ephemerides.csv`) |
| `measure_durations.py`, `score_durations.py` | Measure each transit's length and test each planet for a change over the years (`data/transit_durations.csv`, `data/duration_trends.csv`) |
| `fit_physical_model.py` | Fits a physical transit model to each WASP-167 b sector (`data/wasp167_model.json`) |
| `orbit_animation.html` | Interactive 3D animation of the WASP-167 b result (open in a browser) |
| `check_pulsations.py` | Robustness check: do the duration trends survive removing the stars' periodic brightness signals? |
| `check_second_pipeline.py` | Robustness check: does the WASP-167 b trend appear in MIT's QLP light curves too? Downloads the ten files it needs (`data/wasp167_second_pipeline.csv`) |
| `check_hot_stars.py` | A fair test of the hot-star pattern on planets not in the main sample: rules written at the top of the file before measuring; picks the planets, downloads their QLP light curves (about 135 MB) and scores them (`data/hot_star_sample.csv`, `hot_star_sectors.csv`, `hot_star_test.csv`) |
| `fetch_external.py`, `cross_check.py` | Independent checks (Ivshina & Winn 2022, ExoClock) and JWST / Ariel target lists; writes `data/validation_vs_ivshina_winn.csv` and `data/planet_summary.csv` |

## Data sources

- NASA Exoplanet Archive, Planetary Systems and Planetary Systems Composite tables: https://exoplanetarchive.ipac.caltech.edu
- TESS light curves from the Mikulski Archive for Space Telescopes (MAST), including MIT Quick-Look Pipeline (QLP) light curves: https://archive.stsci.edu
- Ivshina & Winn (2022) transit-timing database: https://transit-timing.github.io/database/
- ExoClock project planet catalogue: https://www.exoclock.space/database/planets
- TrExoLiSTS, JWST transiting-exoplanet observations: https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/trexolists.html
- ESA Ariel Mission Candidate Sample: https://github.com/arielmission-space/Mission_Candidate_Sample

Requires Python with `pandas`, `numpy`, `matplotlib`, `scipy`, `statsmodels` and `astropy`. The data files are included, so the notebook runs without downloading anything.
