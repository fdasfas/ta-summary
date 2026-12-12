"""Shared synthetic OHLCV fixtures for offline unit tests (zero network access)."""

import pathlib
import sys

PKG_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import pandas as pd


def make_daily_df(
    closes: list[float],
    *,
    start: str = "2025-01-02",
    freq: str = "B",
    spread: float = 0.02,
    volume: float = 1_000_000.0,
) -> pd.DataFrame:
    """Build a synthetic OHLCV DataFrame matching standardized columns."""
    dates = pd.date_range(start=start, periods=len(closes), freq=freq)
    rows = []
    for dt, c in zip(dates, closes):
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d %H:%M:%S") if "min" in freq or "h" in freq else dt.strftime("%Y-%m-%d"),
                "open": round(c * (1 - spread / 4), 4),
                "high": round(c * (1 + spread), 4),
                "low": round(c * (1 - spread), 4),
                "close": float(c),
                "volume": float(volume),
            }
        )
    return pd.DataFrame(rows)
