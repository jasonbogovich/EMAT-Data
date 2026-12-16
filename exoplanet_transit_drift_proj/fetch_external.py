"""Download four public reference tables used to check and apply the results.

Output folder: data/external/
  exoclock_planets.json   ExoClock project: its current prediction and priority flag for ~776 planets
  jwst_trexolists.csv     TrExoLiSTS: every JWST transit/eclipse observation, with its status
  ariel_targets.csv       ESA Ariel mission candidate targets (known planets)
  ivshina_winn_times.csv  Ivshina & Winn (2022): 8,667 published mid-transit times (independent check)

Usage:  python fetch_external.py
"""
import pathlib, urllib.request

SOURCES = {
    "exoclock_planets.json": "https://www.exoclock.space/database/planets_json",
    "jwst_trexolists.csv": "https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/03_trexolists_extended.csv",
    "ariel_targets.csv": "https://raw.githubusercontent.com/arielmission-space/Mission_Candidate_Sample/main/target_lists/Ariel_MCS_Known_2026-05-11.csv",
    "ivshina_winn_times.csv": "https://raw.githubusercontent.com/transit-timing/tt/master/3_database/table4.csv",
}
OUT = pathlib.Path(__file__).parent / "data" / "external"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (student data project)"})
        with urllib.request.urlopen(request, timeout=120) as r:
            (OUT / name).write_bytes(r.read())
        print(f"{name}: {(OUT / name).stat().st_size / 1000:.0f} KB")
