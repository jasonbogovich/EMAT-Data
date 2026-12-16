"""Download physical properties of each planetary system in data/planets.csv.

Output: data/system_properties.csv   (one row per planet)

Used to ask whether drift has a physical cause: other planets in the system, a companion
star, an eccentric orbit, or a known record of transit-timing variations.

Usage:  python fetch_properties.py
"""
import io, pathlib, urllib.parse, urllib.request
import pandas as pd

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
HERE = pathlib.Path(__file__).parent
COLUMNS = ("pl_name, sy_pnum, sy_snum, ttv_flag, pl_orbeccen, pl_bmassj, pl_ratdor, "
           "st_teff, st_mass, st_rad, st_vsin")

if __name__ == "__main__":
    names = set(pd.read_csv(HERE / "data" / "planets.csv")["pl_name"])
    query = f"select {COLUMNS} from pscomppars where tran_flag = 1"
    url = TAP + "?" + urllib.parse.urlencode({"query": query, "format": "csv"})
    with urllib.request.urlopen(url, timeout=300) as r:
        props = pd.read_csv(io.BytesIO(r.read()))
    props = props[props["pl_name"].isin(names)].sort_values("pl_name")
    props.to_csv(HERE / "data" / "system_properties.csv", index=False)
    print(f"{len(props)} planets saved")
