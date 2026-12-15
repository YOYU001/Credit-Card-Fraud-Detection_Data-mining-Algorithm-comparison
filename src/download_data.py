"""Download the project datasets into data/ and save them as parquet.

- ULB Credit Card Fraud (2013) from Kaggle (mlg-ulb/creditcardfraud).
- Sparkov simulated transactions from Kaggle (kartik2112/fraud-detection).
- PaySim simulated mobile-money transactions from Kaggle (ealaxi/paysim1), step 10.
- All need KAGGLE_API_TOKEN in .env at the repo root.
- Network failures are retried 3 times.

Re-runnable: a dataset whose parquet output already exists is skipped
unless --force is given.

Usage:
    python src/download_data.py [--only ulb|sparkov|paysim] [--force]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# The OpenML copy of ULB (id 1597) has no `Time` column, so it cannot support a
# time-based split; the original Kaggle release is used instead.
ULB_KAGGLE = "mlg-ulb/creditcardfraud"
SPARKOV_KAGGLE = "kartik2112/fraud-detection"
PAYSIM_KAGGLE = "ealaxi/paysim1"


# Expected (rows, frauds) of each published file; a mismatch means a broken or changed download.
EXPECTED = {
    "ulb": (284_807, 492),
    "fraudTrain": (1_296_675, 7_506),
    "fraudTest": (555_719, 2_145),
    "paysim": (6_362_620, 8_213),
}


def check(name: str, df: pd.DataFrame, label: str) -> None:
    got = (len(df), int(df[label].sum()))
    if got != EXPECTED[name]:
        raise ValueError(f"[{name}] expected (rows, frauds) = {EXPECTED[name]}, got {got}")


def _network_errors() -> tuple[type[BaseException], ...]:
    import requests
    import urllib3

    return (OSError, requests.exceptions.RequestException, urllib3.exceptions.HTTPError)


def retry(fn, what: str, attempts: int = 3, wait: float = 5.0):
    """Call fn(); on a network error wait and try again (large downloads sometimes break).
    Other errors (e.g. bad credentials) are raised immediately."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except _network_errors() as e:
            print(f"[{what}] attempt {i}/{attempts} failed: {type(e).__name__}: {str(e)[:150]}")
            if i == attempts:
                raise
            time.sleep(wait * i)


def kaggle_api():
    # Credentials must be in the environment before kaggle is imported.
    load_dotenv(ROOT / ".env")
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def download_ulb(force: bool) -> None:
    out = DATA / "ulb" / "creditcard.parquet"
    if out.exists() and not force:
        print(f"[ulb] exists, skip: {out}")
        return
    raw = DATA / "ulb" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    print(f"[ulb] downloading {ULB_KAGGLE} ...")
    retry(lambda: kaggle_api().dataset_download_files(ULB_KAGGLE, path=str(raw), unzip=True, quiet=False), "ulb")
    df = pd.read_csv(raw / "creditcard.csv")
    df["Class"] = df["Class"].astype(int)
    check("ulb", df, "Class")
    # Keep the original column order of the Kaggle release: Time, V1..V28, Amount, Class
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    df = df[cols]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"[ulb] saved {out}  shape={df.shape}  fraud={int(df['Class'].sum())}")


def download_sparkov(force: bool) -> None:
    raw = DATA / "sparkov" / "raw"
    outs = {name: DATA / "sparkov" / f"{name}.parquet" for name in ("fraudTrain", "fraudTest")}
    if all(p.exists() for p in outs.values()) and not force:
        print(f"[sparkov] exists, skip: {list(map(str, outs.values()))}")
        return

    raw.mkdir(parents=True, exist_ok=True)
    print(f"[sparkov] downloading {SPARKOV_KAGGLE} ...")
    retry(lambda: kaggle_api().dataset_download_files(SPARKOV_KAGGLE, path=str(raw), unzip=True, quiet=False),
          "sparkov")

    for name, out in outs.items():
        df = pd.read_csv(raw / f"{name}.csv")
        # The CSVs carry an unnamed row-index column; drop it.
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        check(name, df, "is_fraud")
        df.to_parquet(out, index=False)
        print(f"[sparkov] saved {out}  shape={df.shape}  fraud={int(df['is_fraud'].sum())}")


def download_paysim(force: bool) -> None:
    out = DATA / "paysim" / "paysim.parquet"
    if out.exists() and not force:
        print(f"[paysim] exists, skip: {out}")
        return
    raw = DATA / "paysim" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    print(f"[paysim] downloading {PAYSIM_KAGGLE} ...")
    retry(lambda: kaggle_api().dataset_download_files(PAYSIM_KAGGLE, path=str(raw), unzip=True, quiet=False),
          "paysim")
    csvs = sorted(raw.glob("*.csv"))
    if len(csvs) != 1:
        raise ValueError(f"[paysim] expected one CSV in {raw}, found {[c.name for c in csvs]}")
    df = pd.read_csv(csvs[0])
    check("paysim", df, "isFraud")
    df.to_parquet(out, index=False)
    print(f"[paysim] saved {out}  shape={df.shape}  fraud={int(df['isFraud'].sum())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["ulb", "sparkov", "paysim"], help="download only one dataset")
    parser.add_argument("--force", action="store_true", help="re-download even if output exists")
    args = parser.parse_args()

    if args.only in (None, "ulb"):
        download_ulb(args.force)
    if args.only in (None, "sparkov"):
        download_sparkov(args.force)
    if args.only in (None, "paysim"):
        download_paysim(args.force)


if __name__ == "__main__":
    main()
