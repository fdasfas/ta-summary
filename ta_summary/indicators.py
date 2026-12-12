"""Personal backup: lightweight OHLCV technical indicator & sequence compression utilities.

Zero network calls and zero external market-data SDK dependencies (only pandas & numpy).
All functions accept standardized OHLCV DataFrames with columns:
``date``, ``open``, ``high``, ``low``, ``close``, and optionally ``volume`` / ``amount``.
"""

import math

import numpy as np
import pandas as pd

_W_MINUTE_GRID = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240]
# Empirically measured 20-day A-share 3-index average cumulative 15m volume curve (fallback when 15m is absent).
_DEFAULT_W_CUM_PROFILE = [
    0.0, 0.198, 0.2961, 0.3687, 0.4242, 0.4736, 0.5141, 0.5514, 0.5908,
    0.6517, 0.7008, 0.7446, 0.7855, 0.8317, 0.8721, 0.9234, 1.0,
]


def round_val(val, digits: int = 3) -> float | None:
    """Safely round a numeric scalar to ``digits`` decimals, returning ``None`` for missing/NaN values."""
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def clean_str(val, default: str = "") -> str:
    """Normalize an arbitrary scalar into a trimmed string, falling back to ``default`` on NaN/NaT/None."""
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    return default if s.lower() in ("nan", "nat", "none") else s


def add_base_indicators(
    df: pd.DataFrame,
    *,
    include_ma10: bool = False,
    include_ma250: bool = False,
    include_kdj: bool = False,
) -> pd.DataFrame:
    """Attach MA, MACD(12,26,9), Bollinger(20,2), Wilder RSI14, Wilder ATR14, and optional KDJ(9,3,3) columns.

    Enforces full EWM warmup periods (``min_periods``) so newly listed stocks fail closed with ``NaN``
    rather than emitting premature MACD/RSI/ATR signals.
    """
    close = df["close"]
    df["ma5"] = close.rolling(5).mean()
    if include_ma10:
        df["ma10"] = close.rolling(10).mean()
    df["ma20"] = close.rolling(20).mean()
    df["ma60"] = close.rolling(60).mean()
    df["ma120"] = close.rolling(120).mean()
    if include_ma250:
        df["ma250"] = close.rolling(250).mean()

    # Enforce full warmup periods on EWM indicators so sub-IPOs never emit premature MACD/RSI/ATR signals.
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["dif"] = ema12 - ema26
    df["dea"] = df["dif"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["macd"] = (df["dif"] - df["dea"]) * 2

    std20 = close.rolling(20).std()
    df["boll_mid"] = df["ma20"]
    df["boll_up"] = df["ma20"] + 2 * std20
    df["boll_low"] = df["ma20"] - 2 * std20

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    zero_loss = gain.notna() & (loss == 0)
    df["rsi14"] = rsi.where(~zero_loss, np.where(gain > 0, 100.0, 50.0))

    prev_close = close.shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    # Wilder's RMA (alpha=1/14), consistent with RSI14 above.
    df["atr14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    if include_kdj:
        low9 = df["low"].rolling(9).min()
        high9 = df["high"].rolling(9).max()
        rsv = (close - low9) / (high9 - low9).replace(0, np.nan) * 100
        df["k"] = rsv.ewm(com=2, adjust=False).mean()
        df["d"] = df["k"].ewm(com=2, adjust=False).mean()
        df["j"] = 3 * df["k"] - 2 * df["d"]
    return df


def _elapsed_trading_minutes(quote_time: str | None, bar_date: str) -> int:
    """Return elapsed A-share trading minutes (0 pre-open, 1..240 intraday)."""
    if not quote_time or len(quote_time) < 16 or quote_time[:10] != bar_date[:10]:
        return 240
    try:
        hh, mm = int(quote_time[11:13]), int(quote_time[14:16])
    except ValueError:
        return 240
    t = hh * 60 + mm
    if t < 9 * 60 + 25:
        return 0
    if t < 9 * 60 + 30:
        return 1
    if t >= 15 * 60:
        return 240
    if t <= 11 * 60 + 30:
        return max(1, t - (9 * 60 + 30))
    if t < 13 * 60:
        return 120
    return min(240, 120 + (t - 13 * 60))


def _build_volume_profile(intraday_df: pd.DataFrame | None, today_str: str | None = None) -> list[float] | None:
    """Compute target symbol's own recent 20-day 15m cumulative volume curve."""
    if intraday_df is None or intraday_df.empty or "date" not in intraday_df.columns or "volume" not in intraday_df.columns:
        return None
    tmp = intraday_df[["date", "volume"]].copy()
    tmp["dt"] = pd.to_datetime(tmp["date"], errors="coerce")
    tmp["vol"] = pd.to_numeric(tmp["volume"], errors="coerce")
    tmp = tmp.dropna(subset=["dt", "vol"])
    if tmp.empty:
        return None
    tmp["d"] = tmp["dt"].dt.strftime("%Y-%m-%d")
    if today_str:
        tmp = tmp[tmp["d"] < today_str[:10]]
    if tmp.empty:
        return None

    counts = tmp.groupby("d")["dt"].transform("count")
    full = tmp[counts == 16].sort_values("dt")
    days = sorted(full["d"].unique())[-20:]
    if len(days) < 5:
        return None
    full = full[full["d"].isin(days)].copy()
    full["bar_idx"] = full.groupby("d").cumcount()
    full["day_tot"] = full.groupby("d")["vol"].transform("sum")
    full = full[full["day_tot"] > 0]
    if full.empty:
        return None
    full["cum_pct"] = full.groupby("d")["vol"].cumsum() / full["day_tot"]
    prof = full.groupby("bar_idx")["cum_pct"].mean().reindex(range(16))
    if prof.isna().any():
        return None
    vals = [0.0] + [float(v) for v in prof.values]
    vals[-1] = 1.0
    return vals


def _intraday_volume_scale(mins: int, intraday_df: pd.DataFrame | None = None, today_str: str | None = None) -> float:
    if mins <= 0 or mins >= 240:
        return 1.0
    profile = _build_volume_profile(intraday_df, today_str) or _DEFAULT_W_CUM_PROFILE
    if mins < 15:
        # Concave power law matches empirical A-share opening burst (~55% of first-15m volume occurs in first 5m).
        expected_pct = float(profile[1]) * (mins / 15.0) ** 0.55
    else:
        expected_pct = float(np.interp(mins, _W_MINUTE_GRID, profile))
    return 1.0 / max(expected_pct, 0.04)


def _describe_daily_volume(df: pd.DataFrame, quote_time: str | None, intraday_df: pd.DataFrame | None) -> str:
    if len(df) < 6:
        return "无量能数据"
    bar_date = str(df.iloc[-1].get("date", ""))
    mins = _elapsed_trading_minutes(quote_time, bar_date)
    if mins <= 0:
        return "盘前未开盘，暂不折算"
    if mins < 5:
        return "集合竞价/开盘未满5分钟，暂不折算"
    scale = _intraday_volume_scale(mins, intraday_df=intraday_df, today_str=bar_date)
    raw_last = df.iloc[-1]["volume"]
    if pd.isna(raw_last):
        return "无量能数据"
    cur_v = float(raw_last) * scale
    base_v = float(df.iloc[-6:-1]["volume"].mean())
    hist = df.iloc[:-1].tail(59)["volume"].dropna()
    if not (base_v > 0) or hist.empty:
        return "无量能数据"
    ratio = round(cur_v / base_v, 2)
    pct = round(float((hist <= cur_v).mean()) * 100)
    tag = "盘中W型折算, " if mins < 240 else ""
    return f"5日均量比{ratio}x ({tag}近{len(hist) + 1}日{pct}%分位)"


def _describe_intraday_volume(df: pd.DataFrame) -> str:
    if len(df) < 20 or pd.isna(df.iloc[-1].get("volume")):
        return "数据不足"
    cur_v = float(df.iloc[-4:]["volume"].mean())
    if pd.isna(cur_v):
        return "无量能数据"
    if "date" in df.columns:
        dates = df["date"].astype(str)
        slots = dates.iloc[-4:].str.slice(11, 16).tolist()
        if all(len(s) == 5 for s in slots):
            hist_df = df.iloc[:-4].copy()
            hist_df["_d"] = dates.iloc[:-4].str.slice(0, 10)
            hist_df["_t"] = dates.iloc[:-4].str.slice(11, 16)
            matched = hist_df[hist_df["_t"].isin(slots)]
            slot_means = matched.groupby("_d").filter(lambda g: len(g) == len(set(slots))).groupby("_d")["volume"].mean().tail(20)
            if len(slot_means) >= 5 and float(slot_means.mean()) > 0:
                ratio = round(cur_v / float(slot_means.mean()), 2)
                pct = round(float((slot_means <= cur_v).mean()) * 100)
                return f"同时段均量比{ratio}x (近{len(slot_means)}日同时段{pct}%分位)"

    base_v = float(df.iloc[-20:-4]["volume"].mean())
    win = df.tail(80)["volume"].rolling(4).mean().dropna()
    if not (base_v > 0) or win.empty:
        return "无量能数据"
    ratio = round(cur_v / base_v, 2)
    pct = round(float((win <= cur_v).mean()) * 100)
    return f"前16期均量比{ratio}x (近5日{pct}%分位)"


def describe_volume(
    df: pd.DataFrame,
    is_intraday: bool = False,
    quote_time: str | None = None,
    intraday_df: pd.DataFrame | None = None,
) -> str:
    """Summarize daily volume (with A-share W-curve intraday projection) or time-of-day matched 15m volume."""
    if "volume" not in df.columns or df["volume"].isna().all():
        return "无量能数据"
    return _describe_intraday_volume(df) if is_intraday else _describe_daily_volume(df, quote_time, intraday_df)


def ma_arrow(series: pd.Series) -> str:
    """Return single-bar slope direction arrow ('↑', '↓', '→') for a moving average series."""
    s = series.dropna()
    if len(s) < 2:
        return ""
    cur, prev = float(s.iloc[-1]), float(s.iloc[-2])
    return "↑" if cur > prev else ("↓" if cur < prev else "→")


def describe_macd(df: pd.DataFrame, digits: int = 2) -> str:
    """Serialize MACD axis position, golden/death cross state, histogram momentum, and 30-bar price-DIF divergence cue."""
    if len(df) < 2:
        return "数据不足"
    cur, prev = df.iloc[-1], df.iloc[-2]
    if any(pd.isna(row.get(k)) for row in (cur, prev) for k in ("dif", "dea", "macd")):
        return "数据不足"
    axis = "零轴上" if cur["dif"] >= 0 else "零轴下"
    if prev["dif"] <= prev["dea"] and cur["dif"] > cur["dea"]:
        cross = "金叉"
    elif prev["dif"] >= prev["dea"] and cur["dif"] < cur["dea"]:
        cross = "死叉"
    else:
        cross = "多头" if cur["dif"] >= cur["dea"] else "空头"

    if cur["macd"] >= 0:
        bar = "红柱放大" if cur["macd"] >= prev["macd"] else "红柱缩短"
    else:
        bar = "绿柱收敛" if cur["macd"] >= prev["macd"] else "绿柱放大"

    ext = ""
    if len(df) >= 35:
        recent, prior = df.tail(5), df.iloc[-35:-5]
        if recent["high"].max() > prior["high"].max():
            ext = f" | 价破30期高,DIF:{round(float(prior['dif'].max()), digits)}→{round(float(recent['dif'].max()), digits)}"
        elif recent["low"].min() < prior["low"].min():
            ext = f" | 价破30期低,DIF:{round(float(prior['dif'].min()), digits)}→{round(float(recent['dif'].min()), digits)}"

    return f"{axis}{cross}，{bar} (DIF={round(float(cur['dif']), digits)}, DEA={round(float(cur['dea']), digits)}{ext})"


def boll_bandwidth_pair(df: pd.DataFrame) -> tuple[float, float | None] | None:
    """Return (current_bandwidth_pct, 5_bar_prior_bandwidth_pct) from Bollinger columns."""
    if df.empty:
        return None
    cur = df.iloc[-1]
    if pd.isna(cur.get("boll_up")) or pd.isna(cur.get("boll_low")) or pd.isna(cur.get("boll_mid")) or float(cur["boll_mid"]) <= 0:
        return None
    bw_cur = round((float(cur["boll_up"]) - float(cur["boll_low"])) / float(cur["boll_mid"]) * 100, 2)
    bw_prev = None
    if len(df) >= 6:
        prev5 = df.iloc[-6]
        if pd.notna(prev5.get("boll_up")) and pd.notna(prev5.get("boll_low")) and pd.notna(prev5.get("boll_mid")) and float(prev5["boll_mid"]) > 0:
            bw_prev = round((float(prev5["boll_up"]) - float(prev5["boll_low"])) / float(prev5["boll_mid"]) * 100, 2)
    return bw_cur, bw_prev


def describe_boll_break(df: pd.DataFrame, ref_price: float | None, digits: int = 2) -> str | None:
    """Summarize Bollinger extreme breach (%B > 1 or %B < 0) and 5-bar bandwidth expansion/squeeze."""
    if ref_price is None or df.empty:
        return None
    cur = df.iloc[-1]
    up = round_val(cur.get("boll_up"), digits)
    lo = round_val(cur.get("boll_low"), digits)
    bw_pair = boll_bandwidth_pair(df)
    if up is None or lo is None or bw_pair is None or up <= lo or lo <= ref_price <= up:
        return None

    band_val, label = (up, "破上轨") if ref_price > up else (lo, "破下轨")
    pct_diff = (ref_price / band_val - 1) * 100
    pct_b = round((ref_price - lo) / (up - lo), 2)
    bw_cur, bw_prev = bw_pair
    bw_txt = f"带宽{bw_prev}%→{bw_cur}%" if bw_prev is not None else f"带宽{bw_cur}%"
    return f"{label}{band_val}({pct_diff:+.1f}%, %B={pct_b}, {bw_txt})"


def resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV DataFrame into Friday-aligned weekly bars, dropping holiday empty weeks."""
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    tmp = df.copy()
    tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
    tmp = tmp.dropna(subset=["date"]).sort_values("date")
    if tmp.empty:
        return pd.DataFrame()
    agg_map: dict = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in tmp.columns:
        agg_map["volume"] = "sum"
    grouped = tmp.set_index("date").resample("W-FRI")
    weekly = grouped.agg(agg_map)
    weekly["trading_days"] = grouped["close"].count()
    weekly = weekly.dropna(subset=["close"]).reset_index()
    weekly["date"] = weekly["date"].dt.strftime("%Y-%m-%d")
    return weekly


def describe_range_position(
    df: pd.DataFrame,
    latest_price: float,
    digits: int = 2,
    tail_n: int = 250,
    unit: str = "日",
) -> str | None:
    """Summarize rolling high/low channel position and empirical close quantile over tail_n bars."""
    if len(df) < 20 or latest_price <= 0:
        return None
    win = df.tail(tail_n).reset_index(drop=True)
    idx_hi, idx_lo = int(win["high"].idxmax()), int(win["low"].idxmin())
    hi, lo = float(win.loc[idx_hi, "high"]), float(win.loc[idx_lo, "low"])
    if hi <= 0 or lo <= 0:
        return None

    ago_hi, ago_lo = len(win) - 1 - idx_hi, len(win) - 1 - idx_lo
    s0, s1 = (2, 7) if unit == "周" else (2, 10)
    lo_date = clean_str(win.loc[idx_lo, "date"])[s0:s1] if "date" in win.columns else ""
    hi_date = clean_str(win.loc[idx_hi, "date"])[s0:s1] if "date" in win.columns else ""
    lo_tag = f"{lo_date},{ago_lo}{unit}前" if lo_date else f"{ago_lo}{unit}前"
    hi_tag = f"{hi_date},{ago_hi}{unit}前" if hi_date else f"{ago_hi}{unit}前"
    pct_hi = (latest_price / hi - 1) * 100
    pct_lo = (latest_price / lo - 1) * 100
    pos_pct = round((latest_price - lo) / (hi - lo) * 100) if hi > lo else 50
    closes = win["close"].dropna()
    cdf_pct = round(float((closes <= latest_price).mean()) * 100) if not closes.empty else pos_pct
    return (
        f"{round(lo, digits)}({lo_tag}) - {round(hi, digits)}({hi_tag})"
        f" | 距高{pct_hi:+.1f}%, 距低{pct_lo:+.1f}%, 区间位置{pos_pct}%, 收盘{cdf_pct}%分位"
    )


def _max_log_deviation(y: list[float], selected: list[int]) -> tuple[int, float]:
    best_i, best_vd = -1, -1.0
    for s_idx in range(len(selected) - 1):
        a, b = selected[s_idx], selected[s_idx + 1]
        if b - a <= 1:
            continue
        ya, yb, span = y[a], y[b], b - a
        for i in range(a + 1, b):
            vd = abs(y[i] - (ya + (yb - ya) * (i - a) / span))
            if vd > best_vd:
                best_vd, best_i = vd, i
    return best_i, best_vd


def _merge_same_direction(indices: list[int], raw: list[float]) -> list[int]:
    """Collapse consecutive monotonic intermediate PIP nodes so remaining interior points alternate peaks and troughs."""
    if len(indices) <= 2:
        return indices
    merged = [indices[0]]
    for idx in indices[1:]:
        while len(merged) >= 2:
            v_prev = raw[merged[-2]]
            v_mid = raw[merged[-1]]
            v_cur = raw[idx]
            if (v_prev <= v_mid <= v_cur) or (v_prev >= v_mid >= v_cur):
                merged.pop()
            else:
                break
        merged.append(idx)
    return merged


def _fmt_pct_arrow(pct: float) -> str:
    """Format continuous segment percentage change on a transition arrow without arbitrary amplitude cliffs."""
    rounded = round(pct, 1) if abs(pct) < 10 else round(pct)
    if rounded == 0:
        return "0%→"
    if abs(pct) < 10 and rounded != int(rounded):
        return f"{rounded:+.1f}%→"
    return f"{int(rounded):+d}%→"


def extract_pip_path(
    df: pd.DataFrame,
    max_k: int = 10,
    digits: int = 2,
    tail_n: int = 250,
    date_slice: tuple[int, int] = (2, 10),
    min_dev: float = 0.015,
) -> str | None:
    """Compress log-close series via Chung et al. (L_inf) PIP with same-direction merging and continuous % arrows.

    Consecutive monotonic intermediate nodes are collapsed so interior points represent genuine turning points
    (波段拐点), and each transition arrow carries its continuous percentage change (e.g. ``-25%→``).
    """
    if len(df) < 5:
        return None
    win = df.tail(tail_n).reset_index(drop=True)
    raw = win["close"].astype(float).tolist()
    if any(v <= 0 for v in raw):
        return None
    y = [math.log(v) for v in raw]
    n = len(y)
    limit_k = min(max_k, n)
    selected = [0, n - 1]

    while len(selected) < limit_k:
        best_i, best_vd = _max_log_deviation(y, selected)
        if best_i < 0 or best_vd < min_dev:
            break
        selected.append(best_i)
        selected.sort()

    selected = _merge_same_direction(selected, raw)

    start_pos, end_pos = date_slice
    labels = [
        f"现({round(raw[idx], digits)})"
        if idx == n - 1
        else f"{str(win.loc[idx, 'date'])[start_pos:end_pos]}({round(raw[idx], digits)})"
        for idx in selected
    ]
    segments = [labels[0]]
    for k in range(len(selected) - 1):
        pct = (raw[selected[k + 1]] / raw[selected[k]] - 1.0) * 100.0
        segments.append(_fmt_pct_arrow(pct))
        segments.append(labels[k + 1])
    return " ".join(segments)


def summarize_weekly_5y(
    daily_std: pd.DataFrame,
    latest_price: float,
    *,
    digits: int = 2,
) -> tuple[str | None, str | None]:
    """Return 5-year weekly (pos_5y, path_5y) tuple when at least 20 weekly bars exist."""
    weekly = resample_weekly(daily_std)
    if len(weekly) < 20:
        return None, None
    pos_5y = describe_range_position(weekly, latest_price, digits=digits, tail_n=260, unit="周")
    # 260周覆盖一轮完整基钦/政策牛熊周期(约8~10个半年级中级波段)，与250日线统一取10锚点上限
    path_5y = extract_pip_path(weekly, max_k=10, digits=digits, tail_n=260, date_slice=(2, 7))
    return pos_5y, path_5y


def _weekly_effective_days(
    days_in_week: int,
    last_daily_date: str | None,
    quote_time: str | None,
) -> float:
    """Convert elapsed days + intraday W-curve fraction in current week into trading-day equivalents."""
    if days_in_week <= 0:
        return 0.0
    if not quote_time or not last_daily_date or len(quote_time) < 16 or quote_time[:10] != last_daily_date[:10]:
        return float(days_in_week)
    mins = _elapsed_trading_minutes(quote_time, last_daily_date)
    if mins <= 0:
        return float(max(0, days_in_week - 1))
    if mins < 5 and days_in_week == 1:
        return 0.0
    if mins >= 240:
        return float(days_in_week)
    today_frac = 1.0 / _intraday_volume_scale(mins)
    return float(max(0, days_in_week - 1)) + today_frac


def describe_weekly_volume(
    weekly: pd.DataFrame,
    *,
    last_daily_date: str | None = None,
    quote_time: str | None = None,
) -> str:
    """Compare current week's daily-average volume rate against trailing 5-week and 60-week daily-average rates."""
    if len(weekly) < 6 or "volume" not in weekly.columns or pd.isna(weekly.iloc[-1].get("volume")):
        return "无周量能数据"
    cur_raw = float(weekly.iloc[-1]["volume"])
    if cur_raw <= 0:
        return "无周量能数据"
    days_in_week = int(weekly.iloc[-1].get("trading_days") or 5)
    eff_days = _weekly_effective_days(days_in_week, last_daily_date, quote_time)
    if eff_days <= 0:
        return "本周开盘未满5分钟，暂不折算"

    hist_df = weekly.iloc[:-1].tail(59).copy()
    hist_days = pd.to_numeric(hist_df.get("trading_days"), errors="coerce").fillna(5).clip(lower=1)
    hist_rate = (pd.to_numeric(hist_df["volume"], errors="coerce") / hist_days).dropna()
    base_rate = float(hist_rate.tail(5).mean()) if len(hist_rate) >= 5 else 0.0
    if not (base_rate > 0) or hist_rate.empty:
        return "无周量能数据"

    # Normalize both historical weeks (including holiday short weeks) and current week to per-trading-day average volume.
    cur_rate = cur_raw / eff_days
    ratio = round(cur_rate / base_rate, 2)
    pct = round(float((hist_rate <= cur_rate).mean()) * 100)
    tag = f"日均折算({round(eff_days, 1)}/{days_in_week if eff_days >= 4.99 else 5}日), " if eff_days < 4.99 else ""
    return f"5周均量比{ratio}x ({tag}近{len(hist_rate) + 1}周{pct}%分位)"


def summarize_weekly_structure(
    daily_std: pd.DataFrame,
    latest_price: float,
    *,
    price_digits: int = 2,
    macd_digits: int = 3,
    last_daily_date: str | None = None,
    quote_time: str | None = None,
) -> dict:
    """Summarize 5-year weekly structure: key weekly MAs, MACD, projected weekly volume, range & PIP path."""
    weekly = resample_weekly(daily_std)
    if weekly.empty:
        return {"5年位置": None, "5年周线波段拐点": None}
    w_ind = add_base_indicators(weekly, include_ma10=True)
    last_w = w_ind.iloc[-1]
    ma_str = " ".join(
        f"MA{n}:{round_val(last_w.get(f'ma{n}'), price_digits)}{ma_arrow(w_ind[f'ma{n}'])}"
        for n in (5, 10, 20, 60, 120)
        if pd.notna(last_w.get(f"ma{n}"))
    )
    pos_5y = describe_range_position(weekly, latest_price, digits=price_digits, tail_n=260, unit="周") if len(weekly) >= 20 else None
    path_5y = extract_pip_path(weekly, max_k=10, digits=price_digits, tail_n=260, date_slice=(2, 7)) if len(weekly) >= 20 else None
    return {
        "均线": ma_str or None,
        "MACD": describe_macd(w_ind, digits=macd_digits),
        "量能": describe_weekly_volume(weekly, last_daily_date=last_daily_date, quote_time=quote_time),
        "5年位置": pos_5y,
        "5年周线波段拐点": path_5y,
    }


def compute_relative_strength(
    stock_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    *,
    stock_chg_pct: float | None = None,
    bench_chg_pct: float | None = None,
    windows: tuple[int, ...] = (5, 20, 60, 120),
) -> dict[str, float | None]:
    """Compute pure date-aligned excess return spreads (stock% - benchmark%) over multiple horizons."""
    def _clean(frame: pd.DataFrame, col_out: str) -> pd.DataFrame:
        if frame is None or frame.empty or "date" not in frame.columns or "close" not in frame.columns:
            return pd.DataFrame(columns=["d", col_out])
        tmp = pd.DataFrame({
            "d": frame["date"].astype(str).str.slice(0, 10),
            col_out: pd.to_numeric(frame["close"], errors="coerce"),
        })
        return tmp.dropna(subset=[col_out]).loc[lambda x: x[col_out] > 0].drop_duplicates("d", keep="last")

    s_clean = _clean(stock_df, "s")
    b_clean = _clean(bench_df, "b")
    s_last_d = str(s_clean["d"].max()) if not s_clean.empty else ""
    b_last_d = str(b_clean["d"].max()) if not b_clean.empty else ""
    merged = s_clean.merge(b_clean, on="d", how="inner").sort_values("d").reset_index(drop=True)
    out: dict[str, float | None] = {}
    # Guard against cross-day当日差 when stock is suspended or lagged behind benchmark's latest date.
    if stock_chg_pct is not None and bench_chg_pct is not None and s_last_d and s_last_d == b_last_d:
        out["当日差%"] = round(stock_chg_pct - bench_chg_pct, 2)
    else:
        out["当日差%"] = None

    n_rows = len(merged)
    for n in windows:
        if n_rows >= n + 1:
            s_ret = (float(merged.iloc[-1]["s"]) / float(merged.iloc[-1 - n]["s"]) - 1.0) * 100.0
            b_ret = (float(merged.iloc[-1]["b"]) / float(merged.iloc[-1 - n]["b"]) - 1.0) * 100.0
            out[f"{n}日差%"] = round(s_ret - b_ret, 2)
        else:
            out[f"{n}日差%"] = None
    return out


def describe_today_bar(daily_df: pd.DataFrame, rt: dict | None, digits: int = 2) -> str | None:
    """Format today's change% and OHLC bar concisely for candlestick structure visibility."""
    if daily_df.empty:
        return None
    last_d = daily_df.iloc[-1]
    prev_c = float(daily_df.iloc[-2]["close"]) if len(daily_df) > 1 else None
    if rt and rt.get("open", 0) > 0 and rt.get("price", 0) > 0:
        o, c = float(rt["open"]), float(rt["price"])
        h = float(rt["high"]) if rt.get("high", 0) > 0 else max(o, c)
        l = float(rt["low"]) if rt.get("low", 0) > 0 else min(o, c)
        chg = rt["chg_pct"] if rt.get("chg_pct") is not None else ((c / float(rt["prev_close"]) - 1) * 100 if rt.get("prev_close") else None)
    else:
        o, h, l, c = float(last_d["open"]), float(last_d["high"]), float(last_d["low"]), float(last_d["close"])
        chg = (c / prev_c - 1) * 100 if prev_c and prev_c > 0 else None
    chg_s = f"{chg:+.2f}% " if chg is not None else ""
    return f"{chg_s}(开{round(o, digits)}/高{round(h, digits)}/低{round(l, digits)}/收{round(c, digits)})"


def summarize_period_returns(
    df: pd.DataFrame,
    latest_price: float,
    windows: tuple[int, ...] = (5, 20, 60),
) -> dict[str, float | None]:
    """Compute N-trading-day percentage returns ending at latest_price."""
    out: dict[str, float | None] = {}
    if df.empty or latest_price <= 0:
        return {f"{n}日%": None for n in windows}
    closes = pd.to_numeric(df["close"], errors="coerce").dropna().reset_index(drop=True)
    for n in windows:
        if len(closes) >= n + 1:
            base = float(closes.iloc[-1 - n])
            out[f"{n}日%"] = round((latest_price / base - 1) * 100, 2) if base > 0 else None
        else:
            out[f"{n}日%"] = None
    return out


def summarize_market_turnover(
    sh_df: pd.DataFrame,
    sz_df: pd.DataFrame,
    quote_time: str | None = None,
    *,
    fallback_today_yuan: float | None = None,
) -> dict:
    """Summarize SH+SZ market turnover with W-curve intraday projection and historical percentiles."""
    def _clean_amt(frame: pd.DataFrame, col_name: str) -> pd.DataFrame:
        if frame is None or frame.empty or "date" not in frame.columns or "amount" not in frame.columns:
            return pd.DataFrame(columns=["d", col_name])
        tmp = pd.DataFrame({
            "d": frame["date"].astype(str).str.slice(0, 10),
            col_name: pd.to_numeric(frame["amount"], errors="coerce"),
        })
        return tmp.dropna(subset=[col_name]).loc[lambda x: x[col_name] > 0].drop_duplicates("d", keep="last")

    sh_clean = _clean_amt(sh_df, "sh_amt")
    sz_clean = _clean_amt(sz_df, "sz_amt")
    sh_max = str(sh_clean["d"].max()) if not sh_clean.empty else ""
    sz_max = str(sz_clean["d"].max()) if not sz_clean.empty else ""
    merged = sh_clean.merge(sz_clean, on="d", how="inner").sort_values("d").reset_index(drop=True)

    qt_date = str(quote_time or "")[:10]
    # Fail-closed guard: never present stale merged date as today when quote_time is newer or one exchange lacks today's amount.
    if (
        len(merged) >= 1
        and qt_date
        and len(qt_date) == 10
        and qt_date > str(merged.iloc[-1]["d"])
        and fallback_today_yuan is not None
        and fallback_today_yuan > 0
    ):
        hist_tot = (merged["sh_amt"] + merged["sz_amt"]).astype(float)
        cur_amt = float(fallback_today_yuan)
        bar_date = qt_date
        tot = pd.concat([hist_tot, pd.Series([cur_amt])], ignore_index=True)
    elif len(merged) >= 2:
        if sh_max and sz_max and sh_max != sz_max:
            raise RuntimeError(f"两市成交额最新日期不一致(sh:{sh_max}, sz:{sz_max})")
        tot = (merged["sh_amt"] + merged["sz_amt"]).astype(float)
        bar_date = str(merged.iloc[-1]["d"])
        cur_amt = float(tot.iloc[-1])
    else:
        if fallback_today_yuan is not None and fallback_today_yuan > 0:
            return {
                "口径": "沪深两市(个股汇总兜底)",
                "行情时间": quote_time,
                "实时成交额(亿)": round(fallback_today_yuan / 1e8, 2),
                "备注": "历史指数成交额缺失，仅提供实时汇总额",
            }
        raise RuntimeError("两市历史成交额数据不足")

    hist = tot.iloc[:-1]
    prev_amt = float(hist.iloc[-1])
    stale_lag_note: str | None = None
    display_quote_time = quote_time or bar_date
    if qt_date and len(qt_date) == 10 and qt_date > bar_date:
        display_quote_time = bar_date
        stale_lag_note = f"今日({qt_date})两市成交额缺失，已回退至{bar_date}实值"
    mins = _elapsed_trading_minutes(display_quote_time, bar_date)
    if mins <= 0:
        mode, est_amt = "盘前未开盘，暂不折算", None
    elif mins < 5:
        mode, est_amt = "开盘未满5分钟，暂不折算", None
    elif mins < 240:
        scale = _intraday_volume_scale(mins)
        mode, est_amt = "盘中W型折算", cur_amt * scale
    else:
        mode, est_amt = "已收盘实值", cur_amt

    out: dict = {
        "口径": "沪深两市(上证+深成)",
        "日期": bar_date,
        "行情时间": display_quote_time,
        "实时成交额(亿)": round_val(cur_amt / 1e8, 2),
        "全日预估(亿)": round_val(est_amt / 1e8, 2) if est_amt is not None else None,
        "折算状态": mode,
        "上日成交额(亿)": round_val(prev_amt / 1e8, 2),
    }
    if stale_lag_note:
        out["滞后说明"] = stale_lag_note
    if est_amt is not None and prev_amt > 0:
        out["较前日增减(亿)"] = round_val((est_amt - prev_amt) / 1e8, 2)
        out["较前日变化%"] = round_val((est_amt / prev_amt - 1) * 100, 2)
    ref_amt = est_amt if est_amt is not None else None
    if ref_amt is not None:
        if len(hist) >= 5 and float(hist.tail(5).mean()) > 0:
            out["5日均额比"] = round_val(ref_amt / float(hist.tail(5).mean()), 2)
        if len(hist) >= 20 and float(hist.tail(20).mean()) > 0:
            out["20日均额比"] = round_val(ref_amt / float(hist.tail(20).mean()), 2)
        if len(hist) >= 5:
            out["近60日分位%"] = round(float((hist.tail(59) <= ref_amt).mean()) * 100)
        if len(hist) >= 20:
            out["近250日分位%"] = round(float((hist.tail(249) <= ref_amt).mean()) * 100)
    return out
