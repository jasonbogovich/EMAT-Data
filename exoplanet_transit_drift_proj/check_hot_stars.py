"""A fair test of the hot-star pattern, on planets the main analysis never measured.

In the main analysis the three planets whose transit duration changes all orbit hot stars.  I noticed
that after seeing the data, so it could not count as a result.  This script tests it on fresh planets.

RULES, WRITTEN ON 16 DECEMBER 2026 BEFORE ANY OF THESE LIGHT CURVES WAS MEASURED
  Hot group   every transiting planet in the NASA Exoplanet Archive whose star is 7,000 K or hotter
              (the line used in the removed claim), brighter than TESS magnitude 13.5, orbit under
              20 days, transit depth at least 0.2%, and NOT among the 221 planets already tested.
  Cool group  for each hot planet, the 3 untested planets with stars cooler than 6,250 K that are
              closest to it in star brightness, transit depth, transit length and orbital period
              (no planet used twice).
  Known cases TOI-1518 b, KELT-9 b, WASP-167 b (changing) and KELT-20 b (steady), measured the same way
              only to check that this method can see what the main analysis saw.  Not part of the test.
  Data        MIT Quick-Look Pipeline (QLP) light curves from the full TESS camera images.
  Measurement one duration per TESS sector, relative to the planet's own average; a planet is scored
              only with 3 or more sectors (3 or more transits each, duration error under 8%) spanning
              2 years or more.  Same thresholds as score_durations.py.
  Score       trend in duration divided by its uncertainty ("sigmas").
  Prediction  if hot stars really twist orbits, the hot group has more planets with |score| above 3
              than the cool group, and a wider spread of scores.  The cool group should look like noise.
  Verdict     one-sided Fisher exact test on the counts above 3, and the ratio of the spreads with a
              permutation test.  Whatever comes out is reported, including "too few planets to tell".

Outputs:  data/hot_star_sample.csv   the planets chosen, and why
          data/hot_star_sectors.csv  one row per planet per sector
          data/hot_star_test.csv     one row per planet: trend, uncertainty, score

Usage:  python check_hot_stars.py select     choose the planets (asks the NASA Exoplanet Archive)
        python check_hot_stars.py download   fetch the QLP light curves from MAST (a few hundred MB, into data/_fits/qlp)
        python check_hot_stars.py measure    measure every planet
        python check_hot_stars.py test       print the verdict
"""
import io, json, pathlib, sys, urllib.parse, urllib.request, warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.stats import fisher_exact

import measure_transits as mt
from score_durations import weighted_line

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
QLP_DIR = mt.FITS_DIR / "qlp"
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
MAST = "https://mast.stsci.edu/api/v0/invoke"
KNOWN = ["TOI-1518 b", "KELT-9 b", "WASP-167 b", "KELT-20 b"]
HOT, COOL, MIN_DEPTH, PER_HOT = 7000, 6250, 0.2, 3
GRID = 2 * mt.MIN                                    # resolution of the transit template


# ---------------------------------------------------------------- 1. choose the planets
def select():
    query = ("select pl_name, hostname, tic_id, pl_orbper, pl_tranmid, pl_tranmid_systemref, pl_trandep, pl_ratror, "
             "pl_trandur, st_teff, sy_tmag from pscomppars where tran_flag = 1 and sy_tmag < 13.5 and pl_orbper < 20 "
             "and pl_tranmid is not null and pl_trandur is not null and st_teff is not null and tic_id is not null")
    with urllib.request.urlopen(TAP + "?" + urllib.parse.urlencode({"query": query, "format": "csv"}), timeout=300) as r:
        a = pd.read_csv(io.BytesIO(r.read()))
    a["depth_pct"] = a["pl_trandep"].fillna(100 * a["pl_ratror"] ** 2)          # depth from the size ratio if not listed
    a["tic"] = a["tic_id"].str.replace("TIC ", "").astype(int)
    tested = set(pd.read_csv(DATA / "duration_trends.csv")["pl_name"])
    known = a[a["pl_name"].isin(KNOWN)].assign(group="known")
    a = a[~a["pl_name"].isin(tested) & (a["depth_pct"] >= MIN_DEPTH)]
    hot = a[a["st_teff"] >= HOT].sort_values("pl_name").assign(group="hot", matched_to="")
    pool = a[(a["st_teff"] < COOL) & ~a["tic"].isin(hot["tic"])].copy()
    scale = lambda col, f=np.log10: f(pool[col]).std()                             # one unit = one standard deviation
    s_mag, s_depth, s_dur, s_per = pool["sy_tmag"].std(), scale("depth_pct"), scale("pl_trandur"), scale("pl_orbper")
    cool = []
    for _ in range(PER_HOT):                                                       # round-robin, so no hot planet gets all the best matches
        for _, h in hot.iterrows():
            d = (((pool["sy_tmag"] - h["sy_tmag"]) / s_mag) ** 2 + ((np.log10(pool["depth_pct"] / h["depth_pct"])) / s_depth) ** 2
                 + ((np.log10(pool["pl_trandur"] / h["pl_trandur"])) / s_dur) ** 2 + ((np.log10(pool["pl_orbper"] / h["pl_orbper"])) / s_per) ** 2)
            best = d.idxmin()
            cool.append(pool.loc[best].to_dict() | {"group": "cool", "matched_to": h["pl_name"]})
            pool = pool[pool["tic"] != pool.loc[best, "tic"]]
    sample = pd.concat([hot, pd.DataFrame(cool), known], ignore_index=True)
    cols = ["pl_name", "group", "matched_to", "tic", "st_teff", "sy_tmag", "depth_pct", "pl_trandur", "pl_orbper", "pl_tranmid", "pl_tranmid_systemref"]
    sample[cols].to_csv(DATA / "hot_star_sample.csv", index=False)
    print(sample.groupby("group").size().to_string())


# ---------------------------------------------------------------- 2. download
def download():
    QLP_DIR.mkdir(parents=True, exist_ok=True)
    tics = sorted(pd.read_csv(DATA / "hot_star_sample.csv")["tic"].unique())
    uris = []
    for i in range(0, len(tics), 25):
        request = {"service": "Mast.Caom.Filtered", "format": "json", "pagesize": 50000,
                   "params": {"columns": "target_name,sequence_number,dataURL",
                              "filters": [{"paramName": "target_name", "values": [str(t) for t in tics[i:i + 25]]},
                                          {"paramName": "provenance_name", "values": ["QLP"]}]}}
        body = urllib.parse.urlencode({"request": json.dumps(request)}).encode()
        with urllib.request.urlopen(urllib.request.Request(MAST, body), timeout=300) as r:
            uris += [row["dataURL"] for row in json.load(r)["data"] if str(row["dataURL"]).endswith("llc.fits")]
    uris = sorted(set(uris))
    for n, uri in enumerate(uris):
        target = QLP_DIR / uri.split("/")[-1]
        if not target.exists():
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve("https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(uri, safe=":/"), target)
                    break
                except Exception as error:
                    target.unlink(missing_ok=True)
                    if attempt == 2:
                        print("  failed:", uri, error, flush=True)
        if n % 50 == 0:
            print(f"  {n} of {len(uris)} files", flush=True)
    print(f"{len(uris)} QLP light curves for {len(tics)} stars")


# ---------------------------------------------------------------- 3. measure
def load_qlp(path):
    with fits.open(path) as f:
        d = f[1].data
        t, y, q = np.asarray(d["TIME"], float) + mt.BTJD0, np.asarray(d["SAP_FLUX"], float), np.asarray(d["QUALITY"])
        exposure = float(f[1].header["TIMEDEL"])
    ok = (q == 0) & np.isfinite(t) & np.isfinite(y) & (y > 0)
    if ok.sum() < 200:
        return None
    return int(path.name.split("_s")[1][:4]), t[ok], y[ok] / np.median(y[ok]), exposure


def find_dip(t, y, t0, period, dur):
    """Time offset of the deepest transit-length dip when the sector is folded on the orbit, and how far it stands above the noise."""
    phase = ((t - t0) / period + 0.5) % 1.0 - 0.5
    trial = np.arange(-0.5, 0.5, 0.1 * dur / period)
    depth = np.full(len(trial), np.nan)
    for i, c in enumerate(trial):
        d = np.abs((phase - c + 0.5) % 1.0 - 0.5) * period
        inside, near = d < 0.4 * dur, (d > 0.7 * dur) & (d < 2.5 * dur)
        if inside.sum() >= 4 and near.sum() >= 8:
            depth[i] = np.median(y[near]) - np.mean(y[inside])
    if np.all(np.isnan(depth)):
        return None
    k = int(np.nanargmax(depth))
    noise = 1.4826 * np.nanmedian(np.abs(depth - np.nanmedian(depth)))
    return trial[k] * period, depth[k] / noise if noise > 0 else np.inf


def cut(t, y, centres, dur, exposure):
    """The data near each transit, divided by a straight line fitted outside the transit."""
    half, out = max(1.5 * dur, dur / 2 + 1.5 / 24), []
    for tc in centres:
        m = np.abs(t - tc) < half
        x, f = t[m] - tc, y[m]
        outside = np.abs(x) > 0.6 * dur
        if (outside & (x < 0)).sum() < 3 or (outside & (x > 0)).sum() < 3:
            continue
        if (np.abs(x) < 0.5 * dur).sum() < 0.9 * dur / exposure:
            continue
        f = f / np.polyval(np.polyfit(x[outside], f[outside], 1), x)
        scatter = 1.4826 * np.median(np.abs(f[outside] - np.median(f[outside])))
        out.append({"tc": tc, "x": x, "f": f, "scatter": max(scatter, 1e-5)})
    return out


def build_template(windows, shifts, dur):
    """Average transit shape: stack every transit, mirror it (a transit is symmetric), take medians, smooth."""
    x = np.concatenate([w["x"] - s for w, s in zip(windows, shifts)])
    f = np.concatenate([w["f"] for w in windows])
    half = max(1.5 * dur, dur / 2 + 1.5 / 24)
    x, f = np.concatenate([x, -x]), np.concatenate([f, f])
    step = max(GRID, 2 * half / max(len(x) / 12, 20))                             # about 12 points per bin
    edges = np.arange(-half, half + step, step)
    idx = np.digitize(x, edges) - 1
    keep = [k for k in range(len(edges) - 1) if (idx == k).sum() >= 3]
    grid = np.array([0.5 * (edges[k] + edges[k + 1]) for k in keep])
    value = np.array([np.median(f[idx == k]) for k in keep])
    if len(grid) > 15:
        value = savgol_filter(value, 7, 2)
    value[np.abs(grid) > 0.75 * dur] = 1.0
    return grid, value


def blurred(grid, value, blur):
    """A function giving the template as a camera with exposure `blur` would record it."""
    offsets = np.linspace(-blur / 2, blur / 2, max(3, int(round(blur / GRID)) * 2 + 1)) if blur > GRID else np.zeros(1)
    return lambda x: np.interp(x[:, None] + offsets[None, :], grid, value, left=1.0, right=1.0).mean(axis=1)


def fit_sector(windows, shape, rng):
    """One shift per transit first, then one stretch and one depth for the whole sector; error from resampling transits."""
    for w in windows:
        trial = np.arange(-40, 41, 2) * mt.MIN
        w["shift"] = trial[int(np.argmin([np.sum((w["f"] - shape(w["x"] - d)) ** 2) for d in trial]))]
    def fit(ws):
        x = np.concatenate([w["x"] - w["shift"] for w in ws])
        f = np.concatenate([w["f"] for w in ws])
        s = np.concatenate([np.full(len(w["x"]), w["scatter"]) for w in ws])
        model = lambda xx, shift, stretch, depth: 1 + depth * (shape((xx - shift) / stretch) - 1)
        p, _ = curve_fit(model, x, f, p0=[0, 1, 1], sigma=s, bounds=([-0.05, 0.5, 0.2], [0.05, 2.0, 5.0]))
        return p
    try:
        best = fit(windows)
    except Exception:
        return None
    resampled = []
    for _ in range(200):
        try:
            resampled.append(fit([windows[i] for i in rng.integers(0, len(windows), len(windows))])[1])
        except Exception:
            pass
    if len(resampled) < 100:
        return None
    return best[1], float(np.std(resampled)), best[2]


def planet(row):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(int(row["tic"]) % 2**32)
    name, period, dur = row["pl_name"], float(row["pl_orbper"]), float(row["pl_trandur"]) / 24
    t0 = mt.to_bjd_tdb(float(row["pl_tranmid"]), row["pl_tranmid_systemref"])
    sectors = []
    for path in sorted(QLP_DIR.glob(f"hlsp_qlp*{int(row['tic']):016d}*llc.fits")):
        loaded = load_qlp(path)
        if loaded is None:
            continue
        sector, t, y, exposure = loaded
        found = find_dip(t, y, t0, period, dur)
        if found is None or found[1] < 6:                                          # the dip must stand clear of the noise
            continue
        orbits = np.arange(np.ceil((t.min() - t0 - found[0]) / period), np.floor((t.max() - t0 - found[0]) / period) + 1)
        windows = cut(t, y, t0 + orbits * period + found[0], dur, exposure)
        if len(windows) >= 3:
            sectors.append({"sector": sector, "jd": float(np.mean(t)), "exposure": exposure, "windows": windows})
    if len(sectors) < 3:
        return []
    # the template comes from the sharpest data this planet has (shortest exposures)
    sharpest = min(s["exposure"] for s in sectors)
    source = [w for s in sectors if s["exposure"] <= 1.01 * sharpest for w in s["windows"]]
    shifts = np.zeros(len(source))
    for _ in range(3):
        grid, value = build_template(source, shifts, dur)
        if len(grid) < 10 or value.min() > 0.9995:
            return []
        shape = blurred(grid, value, 0)
        trial = np.arange(-40, 41, 2) * mt.MIN
        shifts = np.array([trial[int(np.argmin([np.sum((w["f"] - shape(w["x"] - d)) ** 2) for d in trial]))] for w in source])
    rows = []
    for s in sectors:
        extra = np.sqrt(max(s["exposure"] ** 2 - sharpest ** 2, 0))                # blur beyond what the template already has
        r = fit_sector(s["windows"], blurred(grid, value, extra), rng)
        if r is None:
            continue
        rows.append({"pl_name": name, "sector": s["sector"], "year": round(2000 + (s["jd"] - 2451544.5) / 365.25, 3),
                     "exposure_min": round(s["exposure"] * 1440, 1), "n_transits": len(s["windows"]),
                     "duration_ratio": round(r[0], 5), "duration_ratio_err": round(r[1], 5), "depth_ratio": round(r[2], 4)})
    return rows


def measure():
    sample = pd.read_csv(DATA / "hot_star_sample.csv")
    with Pool(6) as pool:
        results = pool.map(planet, [r for _, r in sample.iterrows()], chunksize=2)
    sectors = pd.DataFrame([r for rs in results for r in rs])
    sectors.to_csv(DATA / "hot_star_sectors.csv", index=False)
    print(f"{len(sectors)} sector measurements for {sectors['pl_name'].nunique()} of {len(sample)} planets")
    score(sample, sectors)


def score(sample, sectors):
    good = sectors[(sectors["duration_ratio_err"] < 0.08) & (sectors["duration_ratio_err"] > 0) & sectors["duration_ratio"].between(0.7, 1.3)]
    rows = []
    for name, s in good.groupby("pl_name"):
        if len(s) < 3 or s["year"].max() - s["year"].min() < 2:
            continue
        slope, err, chi2 = weighted_line((s["year"] - s["year"].mean()).to_numpy(), s["duration_ratio"].to_numpy(), s["duration_ratio_err"].to_numpy())
        rows.append({"pl_name": name, "n_sectors": len(s), "span_years": round(s["year"].max() - s["year"].min(), 2),
                     "trend_pct_per_yr": round(100 * slope, 3), "trend_err": round(100 * err, 3),
                     "sigmas": round(slope / err, 2), "reduced_chi2": round(chi2, 2)})
    table = sample[["pl_name", "group", "matched_to", "st_teff", "sy_tmag", "depth_pct"]].merge(pd.DataFrame(rows), on="pl_name", how="left")
    table.to_csv(DATA / "hot_star_test.csv", index=False)
    return table


# ---------------------------------------------------------------- 4. the verdict
def test():
    table = pd.read_csv(DATA / "hot_star_test.csv")
    scored = table.dropna(subset=["sigmas"])
    print(table.groupby("group")["sigmas"].agg(chosen="size", scored="count").to_string(), "\n")
    print(scored[scored["group"] == "known"][["pl_name", "trend_pct_per_yr", "trend_err", "sigmas"]].to_string(index=False), "\n")
    hot, cool = scored[scored["group"] == "hot"]["sigmas"].to_numpy(), scored[scored["group"] == "cool"]["sigmas"].to_numpy()
    spread = lambda s: 1.4826 * np.median(np.abs(s - np.median(s)))                 # robust spread; 1.0 = pure noise
    above = lambda s: int((np.abs(s) > 3).sum())
    p_counts = fisher_exact([[above(hot), len(hot) - above(hot)], [above(cool), len(cool) - above(cool)]], alternative="greater")[1]
    rng, both = np.random.default_rng(1), np.concatenate([hot, cool])
    ratio = np.std(hot) / np.std(cool)
    shuffled = [np.std(p[:len(hot)]) / np.std(p[len(hot):]) for p in (rng.permutation(both) for _ in range(20000))]
    p_spread = float(np.mean(np.array(shuffled) >= ratio))
    print(f"hot : {len(hot)} planets, {above(hot)} above 3 sigma, spread of scores {np.std(hot):.2f} (robust {spread(hot):.2f})")
    print(f"cool: {len(cool)} planets, {above(cool)} above 3 sigma, spread of scores {np.std(cool):.2f} (robust {spread(cool):.2f})")
    print(f"counts above 3 sigma, hot > cool: p = {p_counts:.3f}      spread ratio {ratio:.2f}: p = {p_spread:.3f}")
    print(scored[scored["group"] == "hot"].sort_values("sigmas", key=abs, ascending=False)
          [["pl_name", "st_teff", "n_sectors", "span_years", "trend_pct_per_yr", "trend_err", "sigmas"]].to_string(index=False))


if __name__ == "__main__":
    {"select": select, "download": download, "measure": measure, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
