from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def load_bitcoin_data(path: str | Path) -> pd.DataFrame:
    """Load Bitcoin OHLCV data and normalize date/numeric columns."""
    df = pd.read_csv(path)
    if "Start" not in df.columns:
        raise ValueError("Expected a 'Start' date column in the Bitcoin dataset.")

    df["Start"] = pd.to_datetime(df["Start"], errors="coerce")
    if "End" in df.columns:
        df["End"] = pd.to_datetime(df["End"], errors="coerce")

    numeric_cols = ["Open", "High", "Low", "Close", "Volume", "Market Cap"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Start", "Close"]).sort_values("Start").reset_index(drop=True)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create date, spread, quarter-end, and next-day movement features."""
    df = df.copy()
    df["year"] = df["Start"].dt.year
    df["month"] = df["Start"].dt.month
    df["day"] = df["Start"].dt.day
    df["open_close"] = df["Open"] - df["Close"]
    df["low_high"] = df["Low"] - df["High"]
    df["is_quarter_end"] = (df["month"] % 3 == 0).astype(int)
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    return df.dropna().reset_index(drop=True)


def get_model_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix and target for next-day direction classification."""
    feature_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Market Cap",
        "open_close",
        "low_high",
        "is_quarter_end",
    ]
    missing = [col for col in feature_cols + ["target"] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[feature_cols], df["target"]
