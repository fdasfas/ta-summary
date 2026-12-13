# ta-summary

A personal backup of the Python scripts I use to summarize price and volume data. They work on local pandas DataFrames. All data stays local, and the scripts make no network requests.

I put the code and tests together with Gemini. I’m a beginner in programming, mathematics, finance, and AI. If you spot a calculation error, a small example in an issue would help me reproduce it.

## What the scripts do

- Calculate moving averages, MACD, Bollinger Bands, RSI(14), ATR(14), and optionally KDJ. Indicators that need more history are left blank.
- Reduce a series of closing prices to a short sequence of dated turning points, with the percentage change between each pair.
- Report where the latest price falls within the high–low range and how it ranks against historical closes.
- Calculate returns over several periods and compare them with a benchmark you supply.
- Estimate full-session volume and turnover from partial data and compare them with recent history.

**Market assumptions.** Intraday estimates use a 240-minute session split into 09:30–11:30 and 13:00–15:00, in exchange local time. The default volume curve and the combined turnover calculation are specific to the Shanghai and Shenzhen markets. Check these assumptions before using those functions elsewhere.

## Quick start

Requires Python 3.11+, pandas 2.0+, and NumPy 1.24+. From the repository root, install the package in editable mode.

```sh
python -m pip install -e .
```

Alternatively, copy `ta_summary/` into a project that already has pandas and NumPy installed.

Use a CSV with one row per trading day, oldest first. Include `date` (YYYY-MM-DD), `open`, `high`, `low`, `close`, and `volume`. The example assumes the last row covers a completed session.

```python
import json
import pandas as pd
import ta_summary as ts

daily = pd.read_csv("daily.csv")
daily = ts.add_base_indicators(daily, include_ma10=True, include_ma250=True)
last = daily.iloc[-1]
price = float(last["close"])
date = str(last["date"])

summary = {
    "latest_bar": ts.describe_today_bar(daily, None),
    "macd": ts.describe_macd(daily),
    "volume": ts.describe_volume(daily, quote_time=f"{date} 15:00:00"),
    "range_250d": ts.describe_range_position(daily, price, tail_n=250),
    "path_250d": ts.extract_pip_path(daily, max_k=10, tail_n=250),
    "weekly": ts.summarize_weekly_structure(
        daily, price, last_daily_date=date, quote_time=f"{date} 15:00:00"
    ),
}
print(json.dumps(summary, ensure_ascii=False, indent=2))
```

For a partial session, pass the actual quote time to both functions that take `quote_time`.

## Reading the output

The example below is an English rendering of selected fields. The package currently returns Chinese text and uses Chinese keys inside nested summaries.

```json
{
  "latest_bar": "+0.90% (open 24.48, high 25.04, low 24.16, close 24.60)",
  "range_250d": "18.18 to 25.28 | 2.7% below high | 35.3% above low | 90% of range | 99th percentile of closes",
  "path_250d": "25-10-24(18.7) +13%→ 26-02-19(21.16) -2.2%→ 26-03-05(20.7) +8.9%→ 26-05-19(22.54) -3.1%→ 26-05-20(21.84) +6.6%→ 26-06-24(23.29) -3%→ 26-07-01(22.6) +8.8%→ latest(24.6)"
}
```

A price can sit 90% of the way from the low to the high while exceeding nearly 99% of past closes. The first figure uses the two extremes. The second uses the distribution of closing prices.

On a moving average, ↑, ↓, and → mean the average rose, fell, or stayed flat compared with its previous valid value. On a price path, the percentage before each arrow measures the change to the next point. The dates show how long each move took.

## How the price path is compressed

`extract_pip_path` uses the Perceptually Important Points (PIP) method described by Chung et al. (2001). It starts with the first and last closes and connects them with a straight line in log-price space. At each step it adds the point with the largest vertical gap from the current line segments.

Selection stops at 10 points by default, or sooner if the largest remaining gap is below `min_dev=0.015` (roughly 1.5% from the fitted price). Multiplying every price by the same positive factor leaves the selected dates unchanged.

The function then removes intermediate points along consecutive moves in the same direction. This can leave fewer than 10 points. The daily summary uses up to 250 trading days, and the weekly summary uses up to 260 weeks.

The last point always represents the latest close. As new bars arrive, earlier points can change. The path is a retrospective sketch of the series.

## Offline tests

```sh
python -m unittest discover -s tests -v
```

## Acknowledgment

If you publish your own implementation and this project helped shape how you summarize price paths or present indicators, I’d appreciate a brief credit in your README, documentation, or article. A single line is plenty.

> The price path format was inspired by [ta-summary](https://github.com/fdasfas/ta-summary).

This acknowledgment is optional. If you share the code or a modified version, please follow the notice requirements in the [license](./LICENSE).

## Disclaimer

I keep these scripts for personal study and reference. They come without any guarantee of accuracy, completeness, or fitness for a particular use. Check the calculations and edge cases yourself. Nothing here constitutes investment advice or a recommendation to buy or sell. You are responsible for your decisions and any resulting losses.

## License

[PolyForm Noncommercial License 1.0.0](./LICENSE). Commercial use is outside the scope of this license.
