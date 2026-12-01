"""Check the measurements against independent sources and build the planet summary.

Inputs:   data/transit_times.csv, data/prediction_tests.csv, data/refit_ephemerides.csv,
          data/planets.csv, data/external/*   (run fetch_external.py first)
Outputs:  data/validation_vs_ivshina_winn.csv  my mid-times next to the same transits measured by Ivshina & Winn (2022)
          data/planet_summary.csv              one row per planet: how far off the archive's default prediction and
                                               ExoClock's prediction are, my new fit, and whether JWST or Ariel will observe it

Usage:  python cross_check.py
"""
import json, re, pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).parent / "data"
JD_2028 = 2461772.0            # 1 July 2028, used to show how well each new fit will hold up


def key(name):
    """'WASP-012 b', 'WASP-12b' and 'wasp 12 b' all become 'wasp12b' so names from different sources can be matched."""
    return re.sub(r"(?<!\d)0+(?=\d)", "", re.sub(r"[^a-z0-9]", "", str(name).lower()))


def robust_sector_mean(values):
    spread = 1.4826 * np.median(np.abs(values - np.median(values)))
    kept = values[np.abs(values - np.median(values)) < max(5 * spread, 3)]
    return (kept.mean(), max(kept.std(ddof=1) / np.sqrt(len(kept)), 0.1)) if len(kept) >= 2 else (np.nan, np.nan)


def main():
    times = pd.read_csv(DATA / "transit_times.csv")
    times = times[(times["t_mid_err_days"] * 1440 < 5) & (times["reduced_chi2"] < 3)]
    tests = pd.read_csv(DATA / "prediction_tests.csv")
    refit = pd.read_csv(DATA / "refit_ephemerides.csv").set_index("pl_name")
    planets = pd.read_csv(DATA / "planets.csv")
    planets["key"] = planets["pl_name"].map(key)

    # ---- 1. validation: the same transits, measured independently ----
    iw = pd.read_csv(DATA / "external" / "ivshina_winn_times.csv")
    iw = iw[iw["Reference"] == "This work"].assign(star=lambda d: d["System"].map(key))     # their own TESS measurements
    star_key = times["pl_name"].map(lambda s: key(re.sub(r"\s[b-z]$", "", re.sub(r"\.0\d$", "", s))))
    rows = []
    for star, g in times.groupby(star_key):
        theirs = iw[iw["star"] == star].sort_values("T_mid")
        if len(theirs) < 2:
            continue
        a = theirs["T_mid"].to_numpy()
        i = np.clip(np.searchsorted(a, g["t_mid_bjd_tdb"]), 1, len(a) - 1)
        j = np.where(np.abs(a[i] - g["t_mid_bjd_tdb"]) < np.abs(a[i - 1] - g["t_mid_bjd_tdb"]), i, i - 1)
        diff = (g["t_mid_bjd_tdb"].to_numpy() - a[j]) * 1440
        same = np.abs(diff) < 30                                                              # same transit
        rows.append(pd.DataFrame({"pl_name": g["pl_name"].to_numpy()[same], "sector": g["sector"].to_numpy()[same],
                                  "my_t_mid": g["t_mid_bjd_tdb"].to_numpy()[same], "their_t_mid": a[j][same],
                                  "difference_min": diff[same].round(3),
                                  "my_err_min": (g["t_mid_err_days"].to_numpy()[same] * 1440).round(3),
                                  "their_err_min": (theirs["Uncertainty (days)"].to_numpy()[j][same] * 1440).round(3)}))
    validation = pd.concat(rows, ignore_index=True)
    validation.to_csv(DATA / "validation_vs_ivshina_winn.csv", index=False)
    d = validation["difference_min"]
    print(f"Validation: {len(validation)} transits of {validation['pl_name'].nunique()} planets; "
          f"median difference {d.median():+.3f} min, robust spread {1.4826 * (d - d.median()).abs().median():.2f} min")

    # ---- 2. one summary row per planet ----
    published = tests[tests["reference"] != "ExoFOP"]
    latest = published.sort_values("sector_jd").groupby(["pl_name", "reference", "pl_pubdate"]).tail(1)
    default = latest[latest["default_flag"] == 1].drop_duplicates("pl_name").set_index("pl_name")
    best = latest.assign(a=latest["error_min"].abs()).sort_values("a").drop_duplicates("pl_name").set_index("pl_name")

    exo = pd.DataFrame(json.load(open(DATA / "external" / "exoclock_planets.json"))).T
    exo["key"] = exo["name"].map(key)
    exo = exo.drop_duplicates("key").set_index("key")
    jwst = pd.read_csv(DATA / "external" / "jwst_trexolists.csv")
    jwst["key"] = (jwst["hostname_nn"].str.strip() + jwst["letter_nn"].str.strip()).map(key)
    upcoming = set(jwst.loc[jwst["Status"].isin(["Flight Ready", "Implementation", "Scheduled"]), "key"])
    ariel = set(pd.read_csv(DATA / "external" / "ariel_targets.csv")["Planet Name"].map(key))

    out = []
    for _, p in planets.iterrows():
        name, k = p["pl_name"], p["key"]
        row = {"pl_name": name, "jwst_upcoming": k in upcoming, "jwst_any": k in set(jwst["key"]), "ariel_candidate": k in ariel}
        if name in default.index:
            dflt = default.loc[name]
            row.update(default_reference=dflt["reference"], default_published=dflt["pl_pubdate"],
                       default_error_min=dflt["error_min"], default_claimed_unc_min=dflt["claimed_unc_min"],
                       tess_sector=dflt["sector"])
        if name in best.index:
            row.update(best_published_reference=best.loc[name, "reference"], best_published_error_min=best.loc[name, "error_min"])
        g = times[times["pl_name"] == name]
        if k in exo.index and len(g):
            e = exo.loc[k]
            g = g[g["sector"] == g["sector"].max()]
            n = np.round((g["t_mid_bjd_tdb"] - float(e["ephem_mid_time"])) / float(e["ephem_period"]))
            omc = ((g["t_mid_bjd_tdb"] - (float(e["ephem_mid_time"]) + n * float(e["ephem_period"]))) * 1440).to_numpy()
            mean, unc = robust_sector_mean(omc) if len(omc) >= 2 else (np.nan, np.nan)
            row.update(exoclock_priority=e["priority"], exoclock_error_min=round(mean, 3), exoclock_error_unc_min=round(unc, 3),
                       exoclock_claimed_unc_min=round(1440 * np.hypot(float(e["ephem_mid_time_e1"]),
                                                                      np.median(n) * float(e["ephem_period_e1"])), 3))
        if name in refit.index:
            r = refit.loc[name]
            orbits_ahead = (JD_2028 - r["t0_bjd_tdb"]) / r["period_days"]
            row.update(new_t0_bjd_tdb=r["t0_bjd_tdb"], new_t0_err_days=r["t0_err_days"], new_period_days=r["period_days"],
                       new_period_err_days=r["period_err_days"], n_transits=r["n_transits"], n_sectors=r["n_sectors"],
                       new_fit_unc_mid2028_min=round(1440 * np.hypot(r["t0_err_days"], orbits_ahead * r["period_err_days"]), 2),
                       period_change_ms_per_yr=r["period_change_ms_per_yr"], period_change_err=r["period_change_err"])
        out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(DATA / "planet_summary.csv", index=False)
    off = summary["default_error_min"].abs()
    print(f"Planet summary: {len(summary)} planets; archive default tested for {off.notna().sum()}, "
          f"off by more than 10 min for {(off > 10).sum()}, more than 30 min for {(off > 30).sum()}")
    ex = summary["exoclock_error_min"].abs()
    print(f"ExoClock prediction tested for {ex.notna().sum()}: median error {ex.median():.2f} min, "
          f"off by more than 5 min for {(ex > 5).sum()}; {summary['exoclock_priority'].isna().sum()} planets are not in ExoClock")


if __name__ == "__main__":
    main()
