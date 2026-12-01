"""Download every TESS light curve listed in data/tess_inventory.csv into data/_fits/.

About 1,865 files of 2 MB each (roughly 3.7 GB).  These originals are NOT uploaded to
GitHub; measure_transits.py reads them and writes a small table of transit times.
Safe to stop and re-run: files already present are skipped.

Usage:  python fetch_all_fits.py
"""
import pathlib, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
HERE = pathlib.Path(__file__).parent
FITS_DIR = HERE / "data" / "_fits"


def fetch(uri):
    path = FITS_DIR / uri.split("/")[-1]
    if path.exists() and path.stat().st_size > 100_000:
        return "have"
    for attempt in range(4):
        try:
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(DOWNLOAD + uri, tmp)
            tmp.rename(path)
            return "new"
        except Exception as e:
            time.sleep(5 * (attempt + 1))
    return "FAILED " + uri


def main():
    FITS_DIR.mkdir(parents=True, exist_ok=True)
    uris = pd.read_csv(HERE / "data" / "tess_inventory.csv")["mast_uri"].tolist()
    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:           # 4 at a time: polite to the archive
        for result in pool.map(fetch, uris):
            done += 1
            if result.startswith("FAILED"):
                print(result, flush=True)
            if done % 100 == 0:
                print(f"{done} of {len(uris)}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
