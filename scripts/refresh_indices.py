"""Refresh / extend data/indices.csv from NSE's daily index files.

NSE publishes one file per trading day with the closing values of every index:
    https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv

Usage (run on your own machine; NSE often blocks cloud servers):
    python scripts/refresh_indices.py                 # append new days up to today
    python scripts/refresh_indices.py --start 2019-01-01   # backfill a longer history

Files are cached in data/raw_indices/ so each day is downloaded once.
The first time you run it, check the column mapping printed at the end: if NSE
renames a column, adjust COLUMNS below.
"""
from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "indices.csv"
CACHE = ROOT / "data" / "raw_indices"
URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
           "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Referer": "https://www.nseindia.com/"}

KEEP = ["Nifty 50", "Nifty Bank", "Nifty IT", "NIFTY Midcap 100", "NIFTY Smallcap 100",
        "Nifty FMCG", "Nifty Pharma", "Nifty Metal", "Nifty Auto", "India VIX"]
COLUMNS = {"Index Name": "indexName", "Index Date": "date", "Open Index Value": "open",
           "High Index Value": "high", "Low Index Value": "low",
           "Closing Index Value": "close", "Change(%)": "pctChange", "P/E": "pe",
           "P/B": "pb", "Div Yield": "divYield", "Turnover (Rs. Cr.)": "turnoverCr"}


def fetch_day(d: date, session: requests.Session) -> pd.DataFrame | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"ind_close_all_{d:%d%m%Y}.csv"
    miss = f.with_suffix(".missing")
    if miss.exists():
        return None
    if not f.exists():
        r = session.get(URL.format(d=d), headers=HEADERS, timeout=30)
        if r.status_code == 404:
            miss.touch()
            return None
        r.raise_for_status()
        f.write_bytes(r.content)
        time.sleep(0.4)
    raw = pd.read_csv(f)
    raw.columns = [c.strip() for c in raw.columns]
    df = raw.rename(columns=COLUMNS)
    df["indexName"] = df["indexName"].str.strip()
    wanted = {k.lower(): k for k in KEEP}
    df = df[df["indexName"].str.lower().isin(wanted)]
    df["indexName"] = df["indexName"].str.lower().map(wanted)   # canonical names
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    cols = [c for c in COLUMNS.values() if c in df.columns]
    return df[cols]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat)
    ap.add_argument("--end", type=date.fromisoformat, default=date.today())
    args = ap.parse_args()

    existing = pd.read_csv(OUT, parse_dates=["date"]) if OUT.exists() else pd.DataFrame()
    start = args.start or (existing["date"].max().date() + timedelta(days=1)
                           if not existing.empty else date(2019, 1, 1))
    s = requests.Session()
    s.get("https://www.nseindia.com", headers=HEADERS, timeout=30)
    frames = [f for d in pd.bdate_range(start, args.end).date
              if (f := fetch_day(d, s)) is not None]
    if not frames:
        print("Nothing new."); return
    new = pd.concat(frames, ignore_index=True)
    merged = (pd.concat([existing, new], ignore_index=True)
              .drop_duplicates(["indexName", "date"], keep="last")
              .sort_values(["indexName", "date"]))
    merged.to_csv(OUT, index=False)
    print(f"Added {len(new)} rows; {merged['date'].min():%Y-%m-%d} to {merged['date'].max():%Y-%m-%d}")
    print(merged.groupby("indexName").size().to_string())


if __name__ == "__main__":
    main()
