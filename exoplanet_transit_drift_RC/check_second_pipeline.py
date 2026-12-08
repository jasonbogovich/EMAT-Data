"""Second-pipeline check of the WASP-167 b transit-duration trend.

The main analysis uses NASA's 2-minute light curves.  MIT's Quick-Look Pipeline (QLP) extracts light
curves for the same TESS visits from the full camera images with different software.  If the trend
is real it should appear in both.

QLP exposures are longer (30 min in 2019, 10 min in 2021, 200 s later), which blurs a transit.
So the template is blurred over each exposure before it is fitted, and as a control the NASA data
is also binned to 30 minutes everywhere and measured the same way.

Output:  data/wasp167_second_pipeline.csv   one row per data source per TESS sector

Usage:  python check_second_pipeline.py      (downloads the ten light curves it needs, about 12 MB, on first run)
"""
import json, pathlib, urllib.parse, urllib.request, warnings
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import curve_fit

import measure_transits as mt
import check_pulsations as cp
from score_durations import weighted_line

HERE = pathlib.Path(__file__).parent
QLP_DIR = mt.FITS_DIR / "qlp"
NAME = "WASP-167 b"
rng = np.random.default_rng(1)


def download_qlp(tic):
    """Fetch the QLP light curves for this star from the MAST archive (skips files already present)."""
    QLP_DIR.mkdir(parents=True, exist_ok=True)
    request = {"service": "Mast.Caom.Filtered", "format": "json",
               "params": {"columns": "sequence_number,dataURL",
                          "filters": [{"paramName": "target_name", "values": [str(tic)]},
                                      {"paramName": "provenance_name", "values": ["QLP"]}]}}
    data = urllib.parse.urlencode({"request": json.dumps(request)}).encode()
    rows = json.load(urllib.request.urlopen(urllib.request.Request("https://mast.stsci.edu/api/v0/invoke", data), timeout=120))["data"]
    for row in rows:
        uri = row["dataURL"]
        target = QLP_DIR / uri.split("/")[-1]
        if not target.exists():
            urllib.request.urlretrieve("https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(uri, safe=":/"), target)
    return sorted(QLP_DIR.glob(f"hlsp_qlp*{tic:016d}*"))


def download_nasa(tic):
    """Fetch NASA's 2-minute light curves for this star (the files listed in data/tess_inventory.csv)."""
    mt.FITS_DIR.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(HERE / "data" / "tess_inventory.csv")
    for uri in inventory.loc[inventory.tic == tic, "mast_uri"]:
        target = mt.FITS_DIR / uri.split("/")[-1]
        if not target.exists():
            urllib.request.urlretrieve("https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(uri, safe=":/"), target)


def load_qlp(path):
    with fits.open(path) as f:
        d = f[1].data
        t, y, q = np.asarray(d["TIME"], float) + mt.BTJD0, np.asarray(d["SAP_FLUX"], float), np.asarray(d["QUALITY"])
        exposure = float(f[1].header["TIMEDEL"])
    ok = (q == 0) & np.isfinite(t) & np.isfinite(y)
    return int(path.name.split("_s")[1][:4]), t[ok], y[ok] / np.median(y[ok]), exposure


def bin_to(t, y, exposure):
    i = np.floor((t - t.min()) / exposure).astype(int)
    n = np.bincount(i)
    ok = n >= 0.8 * exposure / mt.BIN
    return (np.bincount(i, t) / np.maximum(n, 1))[ok], (np.bincount(i, y) / np.maximum(n, 1))[ok]


def main():
    warnings.simplefilter("ignore")
    row = cp.pl.loc[NAME]
    tic, duration = int(row.tic), float(row.pl_trandur) / 24
    times = pd.read_csv(HERE / "data" / "transit_times.csv")
    times = times[(times.pl_name == NAME) & (times.t_mid_err_days * 1440 < 5) & (times.reduced_chi2 < 3)]
    period, t0 = np.polyfit(times.epoch, times.t_mid_bjd_tdb, 1)          # my own ephemeris for this planet

    # the planet's average transit shape, from the 2-minute data (same recipe as the main analysis)
    download_nasa(tic)
    nasa, windows = {}, []
    for path in sorted(mt.FITS_DIR.glob(f"*-{tic:016d}-*s_lc.fits")):
        sector, t, y, e = mt.load_sector(path)
        nasa[sector] = (t, y)
        orbits = np.arange(np.ceil((t.min() - t0) / period), np.floor((t.max() - t0) / period) + 1)
        windows += cp.cut(t, y, e, [(int(k), t0 + k * period) for k in orbits], duration, 1)
    shifts = np.zeros(len(windows))
    for _ in range(3):
        grid, value = mt.build_template(windows, shifts, duration)
        fits_ = [mt.fit_shift(w, grid, value) for w in windows]
        shifts = np.array([f[0] if f else 0.0 for f in fits_])
    template = lambda x: np.interp(x, grid, value, left=1.0, right=1.0)

    def cut(t, y, exposure):
        """One (time, brightness) pair per transit, divided by a straight line fitted outside the transit."""
        half, out = max(1.5 * duration, duration / 2 + 1.5 / 24), []
        for k in np.arange(np.ceil((t.min() - t0) / period), np.floor((t.max() - t0) / period) + 1):
            m = np.abs(t - (t0 + k * period)) < half
            x, f = t[m] - (t0 + k * period), y[m]
            outside = np.abs(x) > 0.6 * duration
            if (outside & (x < 0)).sum() < 3 or (outside & (x > 0)).sum() < 3:
                continue
            if (np.abs(x) < 0.5 * duration).sum() < 0.9 * duration / exposure:
                continue
            out.append((x, f / np.polyval(np.polyfit(x[outside], f[outside], 1), x)))
        return out

    def measure(transits, exposure):
        """One stretch factor for the whole sector; its error from resampling the transits 200 times."""
        steps = max(3, int(round(exposure / mt.BIN)) * 2 + 1) if exposure > 1.5 * mt.BIN else 1
        blur = np.linspace(-exposure / 2, exposure / 2, steps)[None, :] if steps > 1 else np.zeros((1, 1))
        model = lambda x, shift, stretch, depth: 1 + depth * (template((x[:, None] + blur - shift) / stretch).mean(axis=1) - 1)
        fit = lambda ws: curve_fit(model, np.concatenate([w[0] for w in ws]), np.concatenate([w[1] for w in ws]), p0=[0, 1, 1])[0]
        best, resampled = fit(transits), []
        for _ in range(200):
            try:
                resampled.append(fit([transits[i] for i in rng.integers(0, len(transits), len(transits))])[1])
            except Exception:
                pass
        return best[1], np.std(resampled), len(transits)

    year = lambda t: 2000 + (np.mean(t) - 2451544.5) / 365.25
    rows = []
    for path in download_qlp(tic):
        sector, t, y, exposure = load_qlp(path)
        rows.append(("QLP (independent extraction)", sector, year(t), exposure * 1440, *measure(cut(t, y, exposure), exposure)))
    for sector, (t, y) in sorted(nasa.items()):
        rows.append(("NASA 2-minute", sector, year(t), 2.0, *measure(cut(t, y, mt.BIN), mt.BIN)))
        tb, yb = bin_to(t, y, 30 / 1440)
        rows.append(("NASA binned to 30 minutes", sector, year(t), 30.0, *measure(cut(tb, yb, 30 / 1440), 30 / 1440)))
    table = pd.DataFrame(rows, columns=["source", "sector", "year", "exposure_min", "duration_ratio", "duration_ratio_err", "n_transits"])
    table.round(5).to_csv(HERE / "data" / "wasp167_second_pipeline.csv", index=False)
    for source, g in table.groupby("source"):
        slope, err, chi2 = weighted_line((g.year - g.year.mean()).to_numpy(), g.duration_ratio.to_numpy(), g.duration_ratio_err.to_numpy())
        print(f"{source:30s} {100 * slope:+.2f} ± {100 * err:.2f} % per year")


if __name__ == "__main__":
    main()
