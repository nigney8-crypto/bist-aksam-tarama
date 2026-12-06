import pandas as pd

def money_flow_metrics(df, benchmark=None, lookback=20):
    """Price/volume-derived pressure proxies; not exchange buyer/seller tape data."""
    result = {"cmf": None, "mfi": None, "obv_up": None, "relative_strength": None, "flow_score": 0.0}
    required = {"High", "Low", "Close", "Volume"}
    if df is None or len(df) < max(lookback + 2, 16) or not required.issubset(df.columns):
        return result

    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    volume = df["Volume"].fillna(0).astype(float)

    spread = (high - low).replace(0, float("nan"))
    multiplier = (((close - low) - (high - close)) / spread).fillna(0).clip(-1, 1)
    mfv = multiplier * volume
    vol_sum = float(volume.tail(lookback).sum())
    if vol_sum > 0:
        result["cmf"] = float(mfv.tail(lookback).sum() / vol_sum)

    typical = (high + low + close) / 3
    raw_flow = typical * volume
    direction = typical.diff()
    positive = raw_flow.where(direction > 0, 0.0)
    negative = raw_flow.where(direction < 0, 0.0)
    pos_sum = float(positive.tail(14).sum())
    neg_sum = float(negative.tail(14).sum())
    if pos_sum + neg_sum > 0:
        result["mfi"] = float(100 * pos_sum / (pos_sum + neg_sum))

    obv = (volume * close.diff().fillna(0).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))).cumsum()
    if len(obv) >= 6:
        result["obv_up"] = bool(obv.iloc[-1] > obv.iloc[-6])

    if benchmark is not None and not benchmark.empty and "Close" in benchmark.columns:
        b = benchmark["Close"].dropna()
        c = close.dropna()
        common = c.index.intersection(b.index)
        if len(common) >= 6 and float(c.loc[common].iloc[-6]) > 0 and float(b.loc[common].iloc[-6]) > 0:
            stock_ret = float(c.loc[common].iloc[-1] / c.loc[common].iloc[-6] - 1) * 100
            index_ret = float(b.loc[common].iloc[-1] / b.loc[common].iloc[-6] - 1) * 100
            result["relative_strength"] = stock_ret - index_ret

    # Transparent 0-100 ranking aid. Missing data contributes neutral points.
    cmf_points = 50 if result["cmf"] is None else max(0, min(100, 50 + result["cmf"] * 250))
    mfi_points = 50 if result["mfi"] is None else result["mfi"]
    obv_points = 50 if result["obv_up"] is None else (100 if result["obv_up"] else 0)
    rs_points = 50 if result["relative_strength"] is None else max(0, min(100, 50 + result["relative_strength"] * 12.5))
    result["flow_score"] = round(0.35 * cmf_points + 0.30 * mfi_points + 0.20 * obv_points + 0.15 * rs_points, 1)
    return result
