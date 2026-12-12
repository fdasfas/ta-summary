# ta-summary

自用的行情数据压缩与技术指标汇总脚本，仅作个人备份。

> 说明：本仓库的代码、测试及本篇 README 均由 AI 辅助生成（Vibe Coding 产物），作者本人不懂编程，仅作个人日常留档。如发现问题或有改进建议，欢迎提 Issue，方便后续自用优化。

## 简介

将本地日线/周线 OHLCV 表格（仅依赖 `pandas` 和 `numpy`，不含联网与取数逻辑）压缩为紧凑的结构化文本/JSON 摘要，主要包含：

- 常用指标计算（MA、MACD、布林带、RSI14、ATR14、可选 KDJ），数据不足时留空。
- 对数空间拐点压缩（`extract_pip_path`），将价格序列压缩为主要波段拐点并标注每段涨跌幅。
- 区间高低点位置与收盘分位、阶段涨跌幅、基准超额收益差。
- 盘中成交量与成交额折算及历史分位。

## 输出示例

```json
{
  "当日K线": "+0.90% (开24.48/高25.04/低24.16/收24.6)",
  "均线": "MA5:24.65→ MA10:24.55↑ MA20:24.39↑ MA60:23.91↑ MA120:23.2↑ MA250:21.64↑",
  "MACD": "零轴上多头，红柱缩短 (DIF=0.19, DEA=0.19 | 价破30期高,DIF:0.2→0.22)",
  "RSI14": 56.3,
  "ATR14": 0.88,
  "量能": "5日均量比3.23x (盘中W型折算, 近60日100%分位)",
  "阶段涨跌": {
    "5日%": 0.0,
    "20日%": 1.57,
    "60日%": 6.68
  },
  "250日位置": "18.18(25-10-27,248日前) - 25.28(26-10-05,3日前) | 距高-2.7%, 距低+35.3%, 区间位置90%, 收盘99%分位",
  "250日波段拐点": "25-10-24(18.7) +13%→ 26-02-19(21.16) -2.2%→ 26-03-05(20.7) +8.9%→ 26-05-19(22.54) -3.1%→ 26-05-20(21.84) +6.6%→ 26-06-24(23.29) -3%→ 26-07-01(22.6) +8.8%→ 现(24.6)",
  "周线结构": {
    "均线": "MA5:24.47↑ MA10:24.17↑ MA20:23.53↑ MA60:21.16↑ MA120:21.59↑",
    "MACD": "零轴上多头，红柱缩短 (DIF=0.781, DEA=0.762 | 价破30期高,DIF:0.79→0.785)",
    "量能": "5周均量比1.38x (日均折算(3.6/5日), 近60周100%分位)",
    "5年位置": "17.34(25-09,55周前) - 41.64(22-01,248周前) | 距高-40.9%, 距低+41.9%, 区间位置30%, 收盘51%分位",
    "5年周线波段拐点": "22-01(40.89) -24%→ 22-07(31.01) +18%→ 23-01(36.68) -36%→ 23-07(23.57) +28%→ 24-02(30.21) -36%→ 24-08(19.36) +31%→ 25-03(25.34) -29%→ 25-10(17.91) +37%→ 现(24.6)"
  }
}
```

## 用法

需要 Python 3.11+，`pandas` 与 `numpy`。将 `ta_summary/` 放入项目目录或执行 `pip install -e .` 即可调用：

```python
import json
import pandas as pd
import ta_summary as ts

df = pd.read_csv("daily.csv")  # 需包含 date, open, high, low, close, volume
df = ts.add_base_indicators(df, include_ma10=True, include_ma250=True)
price = float(df.iloc[-1]["close"])
last_date = str(df.iloc[-1]["date"])

out = {
    "当日K线": ts.describe_today_bar(df, None),
    "MACD": ts.describe_macd(df),
    "量能": ts.describe_volume(df, quote_time=f"{last_date} 11:30:00"),
    "250日位置": ts.describe_range_position(df, price, tail_n=250),
    "250日波段拐点": ts.extract_pip_path(df, max_k=10, tail_n=250),
    "周线结构": ts.summarize_weekly_structure(df, price, last_daily_date=last_date, quote_time=f"{last_date} 11:30:00"),
}
print(json.dumps(out, ensure_ascii=False, indent=2))
```

离线测试：

```bash
python3 -m unittest discover -s tests -v
```

## 免责声明

- 本项目仅作个人学习与代码备份，不构成任何投资建议或买卖依据。
- 全部内容由 AI 辅助生成，作者不懂代码，不对公式准确性、边界情况或输出结果作任何保证。
- 使用本项目代码或输出所产生的任何后果与损失，均由使用者自行承担。

## License

[MIT License](./LICENSE)
