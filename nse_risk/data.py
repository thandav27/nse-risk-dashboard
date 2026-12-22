"""Load the shipped index snapshot, or a price file from nse-ca-pipeline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_FILE = ROOT / "data" / "indices.csv"
VIX = "India VIX"


def load_indices(path: Path | str = DEFAULT_INDEX_FILE) -> pd.DataFrame:
    """Long table: date, indexName, open, high, low, close, pe, pb, divYield..."""
    df = pd.read_csv(path, parse_dates=["date"])
    df["indexName"] = df["indexName"].str.strip()
    return df.sort_values(["indexName", "date"]).reset_index(drop=True)


def close_panel(long: pd.DataFrame, name_col: str = "indexName",
                value_col: str = "close") -> pd.DataFrame:
    """Wide table: one column per index/stock, indexed by date. Only dates
    where every series has a value are kept, so returns line up."""
    wide = long.pivot(index="date", columns=name_col, values=value_col).sort_index()
    return wide.dropna(how="any")


def load_adjusted_stocks(file) -> pd.DataFrame:
    """Read nse-ca-pipeline's adjusted_prices.csv (or any CSV with date,
    symbol, adj_close / close) into a wide close panel."""
    df = pd.read_csv(file, parse_dates=["date"])
    value = "adj_close" if "adj_close" in df.columns else "close"
    if "symbol" not in df.columns:
        raise ValueError("Expected a 'symbol' column")
    return df.pivot_table(index="date", columns="symbol", values=value).sort_index().dropna(how="any")
