"""Adversarial property & invariant tests for ta_summary.indicators."""

import re
import unittest

import numpy as np
import pandas as pd

import _support  # noqa: F401
import ta_summary.indicators as ti

_ARROW_RE = re.compile(r"\s+[+-]?\d+(?:\.\d+)?%→\s+")


def _split_pip_nodes(path: str) -> list[str]:
    return _ARROW_RE.split(path)


def _extract_pip_arrows(path: str) -> list[str]:
    return re.findall(r"[+-]?\d+(?:\.\d+)?%→", path)


class TestTaIndicators(unittest.TestCase):
    def test_scale_invariance_100x_multiplier(self) -> None:
        # Financial invariance: multiplying prices by 100 must preserve RSI14, ATR/Price ratio, log-PIP dates, and % arrows.
        closes = [1.0 + 0.15 * np.sin(i / 4.0) + 0.002 * i for i in range(260)]
        df_1x = _support.make_daily_df(closes, start="2021-01-01", freq="W-FRI")
        df_100x = df_1x.copy()
        for col in ("open", "high", "low", "close"):
            df_100x[col] = df_100x[col] * 100.0

        ind_1x = ti.add_base_indicators(df_1x, include_ma10=True)
        ind_100x = ti.add_base_indicators(df_100x, include_ma10=True)
        self.assertAlmostEqual(float(ind_1x.iloc[-1]["rsi14"]), float(ind_100x.iloc[-1]["rsi14"]), places=6)

        atr_pct_1x = float(ind_1x.iloc[-1]["atr14"]) / float(ind_1x.iloc[-1]["close"])
        atr_pct_100x = float(ind_100x.iloc[-1]["atr14"]) / float(ind_100x.iloc[-1]["close"])
        self.assertAlmostEqual(atr_pct_1x, atr_pct_100x, places=8)

        path_1x = ti.extract_pip_path(df_1x, max_k=10, digits=4, tail_n=260, date_slice=(2, 7))
        path_100x = ti.extract_pip_path(df_100x, max_k=10, digits=2, tail_n=260, date_slice=(2, 7))
        self.assertIsNotNone(path_1x)
        self.assertIsNotNone(path_100x)
        dates_1x = [seg.split("(")[0] for seg in _split_pip_nodes(path_1x)]  # type: ignore[arg-type]
        dates_100x = [seg.split("(")[0] for seg in _split_pip_nodes(path_100x)]  # type: ignore[arg-type]
        self.assertEqual(dates_1x, dates_100x)
        self.assertEqual(_extract_pip_arrows(path_1x), _extract_pip_arrows(path_100x))  # type: ignore[arg-type]

    def test_pip_merges_same_direction_and_annotates_pct(self) -> None:
        # Pure monotonic exponential downtrend: intermediate PIP nodes must collapse, leaving start -> end with -50%→.
        down = [100.0 * (0.5 ** (i / 99.0)) for i in range(100)]
        path_down = ti.extract_pip_path(_support.make_daily_df(down, start="2025-01-02", spread=0.0), max_k=10, tail_n=100)
        self.assertIsNotNone(path_down)
        self.assertEqual(len(_split_pip_nodes(path_down)), 2)  # type: ignore[arg-type]
        self.assertEqual(_extract_pip_arrows(path_down), ["-50%→"])  # type: ignore[arg-type]

        # Multi-wave descending staircase (40 -> 30 -> 36 -> 24 -> 28 -> 18): interior nodes must strictly alternate.
        anchors = [40.0, 30.0, 36.0, 24.0, 28.0, 18.0]
        wave: list[float] = []
        for a, b in zip(anchors[:-1], anchors[1:]):
            wave.extend(np.linspace(a, b, 20, endpoint=False).tolist())
        wave.append(anchors[-1])
        path_wave = ti.extract_pip_path(_support.make_daily_df(wave, start="2025-01-02", spread=0.0), max_k=10, tail_n=250)
        self.assertIsNotNone(path_wave)
        arrows = _extract_pip_arrows(path_wave)  # type: ignore[arg-type]
        self.assertGreaterEqual(len(arrows), 3)
        signs = [1 if a.startswith("+") else -1 for a in arrows]
        self.assertTrue(all(signs[i] != signs[i + 1] for i in range(len(signs) - 1)), f"Non-alternating arrows: {arrows}")

    def test_volume_scale_monotonicity_and_opening_sanity(self) -> None:
        # Law 1: Intraday projection multiplier must decrease monotonically with elapsed minutes and converge to 1.0.
        scales = [ti._intraday_volume_scale(m) for m in (5, 6, 10, 14, 15, 30, 60, 120, 180, 239, 240)]
        self.assertTrue(all(scales[i] > scales[i + 1] for i in range(len(scales) - 1)))
        self.assertEqual(scales[-1], 1.0)
        # Law 2: At 5 minutes elapsed, scale must stay bounded well below naive 48x linear extrapolation (240/5).
        self.assertLess(scales[0], 15.0)

        # Law 3: Realistic A-share opening surge (~11% of 5d volume in first 5m) stays in sane 0.5x-2.0x range, never 5x+.
        df = _support.make_daily_df([10.0] * 10, start="2026-11-20", volume=1000.0)
        last_d = str(df.iloc[-1]["date"])
        self.assertIn("未满5分钟", ti.describe_volume(df, False, f"{last_d} 09:33:00"))
        self.assertIn("盘前未开盘", ti.describe_volume(df, False, f"{last_d} 09:20:00"))

        df.iloc[-1, df.columns.get_loc("volume")] = 110.0
        msg = ti.describe_volume(df, False, f"{last_d} 09:35:00")
        ratio = float(msg.split("均量比")[1].split("x")[0])
        self.assertTrue(0.5 <= ratio <= 2.0, f"Unexpected projected ratio {ratio}")

        # Zero-volume history & last-bar NaN must not blow up with ZeroDivisionError or nanx.
        df_zero = _support.make_daily_df([10.0] * 10, start="2026-11-20", volume=0.0)
        self.assertEqual(ti.describe_volume(df_zero, False, f"{last_d} 15:00:00"), "无量能数据")
        df.iloc[-1, df.columns.get_loc("volume")] = float("nan")
        self.assertEqual(ti.describe_volume(df, False, f"{last_d} 15:00:00"), "无量能数据")

    def test_ecdf_quantile_bounded_under_extreme_outlier(self) -> None:
        # Outlier peak compresses Min-Max channel to bottom while ECDF rank reflects true historical residence.
        series = [10.0] * 18 + [12.0] + [100.0]
        pos = ti.describe_range_position(_support.make_daily_df(series, spread=0.0), 12.0, tail_n=20)
        self.assertIsNotNone(pos)
        self.assertIn("区间位置2%", pos)  # type: ignore[arg-type]
        self.assertIn("收盘95%分位", pos)  # type: ignore[arg-type]

    def test_weekly_5y_pip_strict_bounds_and_sub_ipo(self) -> None:
        osc = [10.0 * (1.3 if (i // 13) % 2 == 0 else 0.7) for i in range(260)]
        _, path_osc = ti.summarize_weekly_5y(_support.make_daily_df(osc, start="2021-01-01", freq="W-FRI", spread=0.0), osc[-1])
        self.assertIsNotNone(path_osc)
        nodes_osc = _split_pip_nodes(path_osc)  # type: ignore[arg-type]
        self.assertTrue(4 <= len(nodes_osc) <= 10, f"Unexpected node count: {len(nodes_osc)} in {path_osc}")

        flat = [10.0 + (0.005 if i == 100 else 0.0) for i in range(260)]
        _, path_flat = ti.summarize_weekly_5y(_support.make_daily_df(flat, start="2021-01-01", freq="W-FRI", spread=0.0), flat[-1])
        self.assertIsNotNone(path_flat)
        self.assertEqual(len(_split_pip_nodes(path_flat)), 2)  # type: ignore[arg-type]

        self.assertEqual(ti.summarize_weekly_5y(_support.make_daily_df([10.0] * 10, freq="W-FRI"), 10.0), (None, None))

    def test_market_turnover_projection_and_period_returns(self) -> None:
        sh = _support.make_daily_df([3600.0 + i for i in range(65)], start="2026-09-01")
        sz = _support.make_daily_df([10600.0 + i * 2 for i in range(65)], start="2026-09-01")
        # Historical 64 days steady at 14,000亿 (6000亿 + 8000亿); midday 11:30 hits 10,909亿.
        sh["amount"] = 6000e8
        sz["amount"] = 8000e8
        last_d = str(sh.iloc[-1]["date"])
        sh.iloc[-1, sh.columns.get_loc("amount")] = 5199.51e8
        sz.iloc[-1, sz.columns.get_loc("amount")] = 5709.57e8

        midday = ti.summarize_market_turnover(sh, sz, quote_time=f"{last_d} 11:30:00")
        self.assertEqual(midday["折算状态"], "盘中W型折算")
        self.assertEqual(midday["实时成交额(亿)"], 10909.08)
        self.assertGreater(midday["全日预估(亿)"], 17000.0)
        self.assertEqual(midday["上日成交额(亿)"], 14000.0)
        self.assertEqual(midday["近60日分位%"], 100)

        # Auction < 5m must refuse projection instead of amplifying opening noise.
        early = ti.summarize_market_turnover(sh, sz, quote_time=f"{last_d} 09:27:00")
        self.assertIsNone(early["全日预估(亿)"])
        self.assertIn("未满5分钟", early["折算状态"])

        # Settled post-close keeps raw turnover with zero extrapolation.
        sh.iloc[-1, sh.columns.get_loc("amount")] = 7000e8
        sz.iloc[-1, sz.columns.get_loc("amount")] = 8400e8
        settled = ti.summarize_market_turnover(sh, sz, quote_time=f"{last_d} 15:05:00")
        self.assertEqual(settled["折算状态"], "已收盘实值")
        self.assertEqual(settled["较前日增减(亿)"], 1400.0)
        self.assertEqual(settled["较前日变化%"], 10.0)
        self.assertEqual(settled["5日均额比"], 1.1)

        # Scale invariance check on 5/20/60-day style returns.
        df_s = _support.make_daily_df([100.0 + i for i in range(65)], start="2026-09-01")
        r1 = ti.summarize_period_returns(df_s, 164.0, windows=(5, 20, 60))
        df_s2 = df_s.copy()
        df_s2["close"] = df_s2["close"] * 100.0
        r2 = ti.summarize_period_returns(df_s2, 16400.0, windows=(5, 20, 60))
        self.assertEqual(r1, r2)
        self.assertEqual(r1["5日%"], round((164.0 / 159.0 - 1) * 100, 2))

    def test_weekly_structure_projection_and_date_aligned_rs(self) -> None:
        # 1. Weekly volume projection scales partial-week elapsed trading days cleanly, guarding Monday <5m.
        daily_w = _support.make_daily_df([10.0 + i * 0.01 for i in range(400)], start="2025-05-05", volume=1000.0)
        weekly = ti.resample_weekly(daily_w)
        # Force last week to be partial (Monday only, 1 trading day).
        mon_weekly = weekly.copy()
        mon_weekly.iloc[-1, mon_weekly.columns.get_loc("trading_days")] = 1
        mon_weekly.iloc[-1, mon_weekly.columns.get_loc("volume")] = 500.0
        self.assertIn("未满5分钟", ti.describe_weekly_volume(mon_weekly, last_daily_date="2026-12-07", quote_time="2026-12-07 09:32:00"))

        # Wed midday (~2.59 trading days elapsed out of 5): 2590 volume ~= 5000 projected -> 1.0x 5-week avg (5 * 1000).
        wed_weekly = weekly.copy()
        wed_weekly.iloc[-1, wed_weekly.columns.get_loc("trading_days")] = 3
        wed_weekly.iloc[-1, wed_weekly.columns.get_loc("volume")] = 2590.8
        vol_txt = ti.describe_weekly_volume(wed_weekly, last_daily_date="2026-12-09", quote_time="2026-12-09 11:30:00")
        self.assertIn("折算(2.6/5日)", vol_txt)
        ratio = float(vol_txt.split("5周均量比")[1].split("x")[0])
        self.assertAlmostEqual(ratio, 1.0, places=1)

        # Full weekly structure includes weekly MAs, MACD, 量能, and 5y position/path.
        w_struct = ti.summarize_weekly_structure(daily_w, float(daily_w.iloc[-1]["close"]))
        self.assertIn("MA5:", str(w_struct["均线"]))
        self.assertIn("DIF=", str(w_struct["MACD"]))
        self.assertTrue(w_struct["5年位置"] and w_struct["5年周线波段拐点"])

        # 2. Date-aligned RS must exclude stock suspension days so N-day horizon stays calendar-aligned.
        bench = _support.make_daily_df([100.0] * 30, start="2026-10-01")
        bench.iloc[-1, bench.columns.get_loc("close")] = 110.0  # +10%
        stock = bench.drop(index=[20, 21, 22]).copy()  # 3-day trading halt mid-window
        stock.iloc[-1, stock.columns.get_loc("close")] = 115.0  # +15%
        rs = ti.compute_relative_strength(stock, bench, stock_chg_pct=2.0, bench_chg_pct=0.5, windows=(5, 20, 60))
        self.assertEqual((rs["当日差%"], rs["5日差%"], rs["20日差%"], rs["60日差%"]), (1.5, 5.0, 5.0, None))
        # Suspended stock lagging bench latest date must fail closed on 当日差%.
        halted = stock.iloc[:-1].copy()
        rs_halted = ti.compute_relative_strength(halted, bench, stock_chg_pct=2.0, bench_chg_pct=0.5, windows=(5,))
        self.assertIsNone(rs_halted["当日差%"])

        # Holiday short week (3 trading days with 3/5 volume) must retain 1.0x daily-average ratio.
        hol_w = wed_weekly.copy()
        hol_w.iloc[-2, hol_w.columns.get_loc("trading_days")] = 3
        hol_w.iloc[-2, hol_w.columns.get_loc("volume")] = 3000.0
        hol_txt = ti.describe_weekly_volume(hol_w, last_daily_date="2026-12-09", quote_time="2026-12-09 11:30:00")
        self.assertAlmostEqual(float(hol_txt.split("5周均量比")[1].split("x")[0]), 1.0, places=1)

        # Fail-closed: mismatched latest sh/sz turnover dates must raise rather than silently using yesterday.
        sh_m = _support.make_daily_df([3600.0] * 5, start="2026-12-01")
        sz_m = _support.make_daily_df([10600.0] * 4, start="2026-12-01")
        sh_m["amount"], sz_m["amount"] = 6000e8, 8000e8
        with self.assertRaises(RuntimeError):
            ti.summarize_market_turnover(sh_m, sz_m)

        # Lagging quote_time (> latest bar) without today's fallback must revert 行情时间 to bar_date with 滞后说明.
        sz_ok = sh_m.copy()
        sz_ok["amount"] = 8000e8
        lagged = ti.summarize_market_turnover(sh_m, sz_ok, quote_time="2026-12-10 10:30:00")
        self.assertEqual(lagged["行情时间"], str(sh_m.iloc[-1]["date"]))
        self.assertIn("滞后说明", lagged)

    def test_sub_ipo_ewm_warmup_fail_closed(self) -> None:
        # < 14 bars: ATR14 & RSI14 & MACD all remain NaN / 数据不足; 15 bars activates RSI14/ATR14.
        short10 = ti.add_base_indicators(_support.make_daily_df([10.0 + i * 0.2 for i in range(10)]))
        self.assertTrue(pd.isna(short10.iloc[-1]["atr14"]))
        self.assertTrue(pd.isna(short10.iloc[-1]["rsi14"]))
        self.assertEqual(ti.describe_macd(short10), "数据不足")

        bars14 = ti.add_base_indicators(_support.make_daily_df([10.0 + i * 0.2 for i in range(14)]))
        self.assertTrue(pd.notna(bars14.iloc[-1]["atr14"]))
        self.assertTrue(pd.isna(bars14.iloc[-1]["rsi14"]))

        bars15 = ti.add_base_indicators(_support.make_daily_df([10.0 + i * 0.2 for i in range(15)]))
        self.assertTrue(pd.notna(bars15.iloc[-1]["rsi14"]))

        # Exact 34-bar MACD boundary has cur macd finite but prev macd NaN -> must still return 数据不足 until bar 35.
        bars34 = ti.add_base_indicators(_support.make_daily_df([10.0 + i * 0.1 for i in range(34)]))
        self.assertEqual(ti.describe_macd(bars34), "数据不足")
        bars35 = ti.add_base_indicators(_support.make_daily_df([10.0 + i * 0.1 for i in range(35)]))
        self.assertNotEqual(ti.describe_macd(bars35), "数据不足")

        # Near-IPO (60 daily bars ~12 weekly bars): daily MACD works while weekly MACD cleanly reports 数据不足.
        ipo60 = _support.make_daily_df([10.0 + 0.05 * i for i in range(60)], start="2026-09-01")
        self.assertNotEqual(ti.describe_macd(ti.add_base_indicators(ipo60)), "数据不足")
        w_ipo = ti.summarize_weekly_structure(ipo60, float(ipo60.iloc[-1]["close"]))
        self.assertEqual(w_ipo["MACD"], "数据不足")


if __name__ == "__main__":
    unittest.main()
