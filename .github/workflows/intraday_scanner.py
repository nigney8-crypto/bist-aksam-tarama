import os, re, json, time, base64
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import yfinance as yf
import pykap
from flow_metrics import money_flow_metrics

TZ = ZoneInfo("Europe/Istanbul")
API = "https://api.github.com"
REPO = os.getenv("GITHUB_REPOSITORY", "nigney8-crypto/bist-aksam-tarama")
TOKEN = os.getenv("GITHUB_TOKEN", "")
STATE_PATH = "intraday_state.json"

def telegram(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Telegram secrets eksik.")
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": message}, timeout=20)
    r.raise_for_status()
    if not r.json().get("ok"):
        raise RuntimeError(r.json().get("description", "Telegram gönderim hatası"))

def get_state():
    if not TOKEN:
        raise RuntimeError("GITHUB_TOKEN bulunamadı; sinyal tekrarını önlemek için kalıcı durum gerekli.")
    h = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"}
    r = requests.get(f"{API}/repos/{REPO}/contents/{STATE_PATH}", headers=h, timeout=20)
    if r.status_code == 404:
        return {"active": None, "last_signal": {}, "last_watch": {}, "last_breadth_update": None, "last_tralt_update": None}, None, h
    r.raise_for_status()
    obj = r.json()
    raw = base64.b64decode(obj["content"]).decode("utf-8")
    try:
        state = json.loads(raw)
    except Exception:
        state = {"active": None, "last_signal": {}}
    state.setdefault("active", None)
    state.setdefault("last_signal", {})
    state.setdefault("last_watch", {})
    state.setdefault("last_breadth_update", None)
    state.setdefault("last_tralt_update", None)
    return state, obj["sha"], h

def save_state(state, sha, headers):
    body = json.dumps(state, ensure_ascii=False, indent=2)
    payload = {"message": "Update intraday signal state", "content": base64.b64encode(body.encode()).decode()}
    if sha:
        payload["sha"] = sha
    r = requests.put(f"{API}/repos/{REPO}/contents/{STATE_PATH}",
                     headers=headers, json=payload, timeout=20)
    r.raise_for_status()

def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, float("nan"))
    result = 100 - 100/(1 + rs)
    result = result.mask((dn == 0) & (up > 0), 100)
    result = result.mask((dn == 0) & (up == 0), 50)
    return result

def get_symbol_frame(data, symbol, batch_size):
    if data is None or data.empty:
        return None
    symbol = str(symbol).strip().upper()
    if isinstance(data.columns, pd.MultiIndex):
        # yfinance versions may return (Ticker, Price) or (Price, Ticker).
        for level in range(data.columns.nlevels):
            vals = [str(x).strip().upper() for x in data.columns.get_level_values(level)]
            if symbol in vals:
                try:
                    frame = data.xs(symbol, axis=1, level=level, drop_level=True).copy()
                    if isinstance(frame.columns, pd.MultiIndex):
                        frame.columns = frame.columns.get_level_values(-1)
                    frame.columns = [str(x).strip().title() for x in frame.columns]
                    return frame
                except Exception as exc:
                    print("Kolon ayirma hatasi", symbol, str(exc))
        return None
    if batch_size == 1:
        frame = data.copy()
        frame.columns = [str(x).strip().title() for x in frame.columns]
        return frame
    return None

def prepare_closed(df, now):
    if df is None or df.empty:
        return None
    df = df.copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(TZ)
    # Bar timestamp is its opening time; use only bars whose 5-minute interval has ended.
    df = df[df.index + pd.Timedelta(minutes=5) <= pd.Timestamp(now - timedelta(seconds=45))]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not set(needed).issubset(df.columns):
        return None
    return df.dropna(subset=["Close", "High", "Low"])

def detect_support_retest(df, atr_value, vwap_value, rsi_value, volume_ratio):
    """Find a confirmed third-or-later retest of a prior intraday support cluster."""
    i = len(df) - 1
    start = max(2, i - 48)
    lows = df["Low"].astype(float)
    pivots = []
    # Only use completed bars strictly before the current signal bar.
    for j in range(start + 2, i - 2):
        if (lows.iloc[j] <= lows.iloc[j-1] and lows.iloc[j] <= lows.iloc[j-2]
                and lows.iloc[j] <= lows.iloc[j+1] and lows.iloc[j] <= lows.iloc[j+2]):
            pivots.append((j, float(lows.iloc[j])))
    if len(pivots) < 2 or atr_value <= 0:
        return None
    tolerance = max(0.0035, min(0.006, 0.30 * atr_value / float(df["Close"].iloc[-1])))
    clusters = []
    for idx, price in pivots:
        placed = False
        for cluster in clusters:
            center = sum(x[1] for x in cluster) / len(cluster)
            if abs(price - center) / center <= tolerance:
                cluster.append((idx, price))
                placed = True
                break
        if not placed:
            clusters.append([(idx, price)])
    clusters = [c for c in clusters if len(c) >= 2]
    if not clusters:
        return None
    cluster = max(clusters, key=lambda c: (len(c), c[-1][0]))
    # Touches must be separated; a single sideways cluster is not multiple tests.
    distinct = []
    for point in cluster:
        if not distinct or point[0] - distinct[-1][0] >= 4:
            distinct.append(point)
    if len(distinct) < 2:
        return None
    support = float(pd.Series([x[1] for x in distinct]).median())
    current = df.iloc[-1]
    low, close, opn = float(current["Low"]), float(current["Close"]), float(current["Open"])
    if abs(low - support) / support > tolerance:
        return None
    if close <= support or volume_ratio < 1.00 or rsi_value < 42 or rsi_value > 76:
        return None
    candle_range = max(float(current["High"]) - low, 1e-9)
    lower_wick = min(opn, close) - low
    if close <= opn and lower_wick / candle_range < 0.35:
        return None
    risk_stop = support - max(0.60 * atr_value, support * 0.004)
    risk = close - risk_stop
    if risk <= 0:
        return None
    # Prefer a nearby overhead resistance, but never accept less than 1.2R.
    prior_highs = df["High"].iloc[max(0, i-36):i].astype(float)
    overhead = prior_highs[prior_highs > close * 1.002]
    target = close + 1.8 * risk
    if len(overhead):
        nearest = float(overhead.min())
        if nearest >= close + 1.2 * risk:
            target = min(target, nearest)
    return {"level": support, "touches": len(distinct), "stop": risk_stop,
            "target": target, "tolerance_pct": tolerance * 100}



def detect_support_approach(df, atr_value, volume_ratio, rsi_value):
    """Early warning when price approaches a repeatedly tested support, before bounce confirmation."""
    i = len(df) - 1
    start = max(2, i - 48)
    lows = df["Low"].astype(float)
    pivots = []
    for j in range(start + 2, i - 2):
        if (lows.iloc[j] <= lows.iloc[j-1] and lows.iloc[j] <= lows.iloc[j-2]
                and lows.iloc[j] <= lows.iloc[j+1] and lows.iloc[j] <= lows.iloc[j+2]):
            pivots.append((j, float(lows.iloc[j])))
    if len(pivots) < 2 or atr_value <= 0:
        return None
    last_close = float(df["Close"].iloc[-1])
    tolerance = max(0.0035, min(0.006, 0.30 * atr_value / last_close))
    clusters = []
    for idx, price in pivots:
        for cluster in clusters:
            center = sum(x[1] for x in cluster) / len(cluster)
            if abs(price - center) / center <= tolerance:
                cluster.append((idx, price))
                break
        else:
            clusters.append([(idx, price)])
    clusters = [x for x in clusters if len(x) >= 2]
    if not clusters:
        return None
    cluster = max(clusters, key=lambda x: (len(x), x[-1][0]))
    distinct = []
    for point in cluster:
        if not distinct or point[0] - distinct[-1][0] >= 4:
            distinct.append(point)
    if len(distinct) < 2:
        return None
    support = float(pd.Series([x[1] for x in distinct]).median())
    distance_pct = (last_close / support - 1.0) * 100.0
    if distance_pct < 0.10 or distance_pct > max(1.50, tolerance * 240):
        return None
    # Avoid warnings on a confirmed breakdown; keep early setups only while support holds.
    if last_close < support * (1 - tolerance * 0.50):
        return None
    if volume_ratio < 0.90 or rsi_value < 40 or rsi_value > 78:
        return None
    recent = df["Close"].astype(float).iloc[-3:]
    falling_toward = recent.iloc[-1] <= recent.iloc[-2] or float(df["Low"].iloc[-1]) <= support * (1 + tolerance)
    if not falling_toward:
        return None
    return {"level": support, "touches": len(distinct), "distance_pct": distance_pct,
            "tolerance_pct": tolerance * 100}

def detect_range_breakout(df, atr_value, vwap_value, rsi_value, volume_ratio):
    """Detect a fresh high-volume break from a tight intraday range."""
    if df is None or len(df) < 16 or atr_value <= 0:
        return None
    prior = df.iloc[-13:-1]
    current = df.iloc[-1]
    close = float(current["Close"])
    prior_high = float(prior["High"].max())
    prior_low = float(prior["Low"].min())
    band_pct = (prior_high - prior_low) / max(prior_low, 1e-9) * 100
    max_band_pct = max(1.30, (3.5 * atr_value / close) * 100)
    ema9 = df["Close"].astype(float).ewm(span=9, adjust=False).mean()
    if band_pct > max_band_pct:
        return None
    if close < prior_high * 1.001 or close <= vwap_value:
        return None
    if volume_ratio < 1.50 or not (50 <= rsi_value <= 82):
        return None
    if not (ema9.iloc[-1] > ema9.iloc[-2] and close > ema9.iloc[-1]):
        return None
    candle_range = max(float(current["High"]) - float(current["Low"]), 1e-9)
    upper_wick = float(current["High"]) - close
    if upper_wick / candle_range > 0.55:
        return None
    return {"range_high": prior_high, "range_low": prior_low,
            "band_pct": band_pct, "volume_ratio": volume_ratio}


def make_signal(df, benchmark=None):
    if df is None or len(df) < 20:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)
    e9 = c.ewm(span=9, adjust=False).mean()
    e21 = c.ewm(span=21, adjust=False).mean()
    rr = rsi(c)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    typical = (h + l + c) / 3
    day = pd.Series(df.index.date, index=df.index)
    pv = typical * v
    vwap = pv.groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, float("nan"))
    bars15 = df.resample("15min", label="left", closed="left").agg(
        {"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
    bars15 = bars15[bars15.index + pd.Timedelta(minutes=15) <= df.index[-1] + pd.Timedelta(minutes=5)]
    if len(bars15) < 8:
        return None
    c15 = bars15["Close"]
    ema20_15 = c15.ewm(span=20, adjust=False).mean()
    ema50_15 = c15.ewm(span=50, adjust=False).mean()
    i = len(df)-1
    if i < 2 or pd.isna(rr.iloc[i]) or pd.isna(atr.iloc[i]) or pd.isna(vwap.iloc[i]):
        return None
    vol_avg = float(v.iloc[max(0, i-20):i].mean())
    vol_ratio = float(v.iloc[i] / vol_avg) if vol_avg > 0 else 0
    flow = money_flow_metrics(df, benchmark=benchmark, lookback=20)
    cross_up = e9.iloc[i] > e21.iloc[i] and e9.iloc[i-1] <= e21.iloc[i-1]
    ema_rising = e9.iloc[i] > e9.iloc[i-1] > e9.iloc[i-2]
    price_momentum = c.iloc[i] > c.iloc[i-1] and c.iloc[i] > e9.iloc[i]
    prior_high = float(h.iloc[max(0, i-6):i].max())
    breakout = c.iloc[i] >= prior_high * 0.999
    continuation = e9.iloc[i] > e21.iloc[i] and ema_rising and price_momentum
    trend_ok = ema20_15.iloc[-1] > ema50_15.iloc[-1] and c15.iloc[-1] > ema20_15.iloc[-1]
    early_trend_ok = c15.iloc[-1] > ema20_15.iloc[-1] and ema20_15.iloc[-1] >= ema20_15.iloc[-2]
    flow_ok = ((flow["cmf"] is None or flow["cmf"] > -0.15) and
               (flow["mfi"] is None or flow["mfi"] >= 45) and
               (flow["relative_strength"] is None or flow["relative_strength"] >= -0.50))
    common_ok = c.iloc[i] > vwap.iloc[i] and atr.iloc[i] > 0 and 48 <= rr.iloc[i] <= 78
    confirmed = ((cross_up or (continuation and (breakout or vol_ratio >= 1.5))) and
                 trend_ok and common_ok and rr.iloc[i] >= 50 and
                 vol_ratio >= 1.15 and flow_ok)
    early = (not confirmed and (cross_up or (ema_rising and price_momentum and
             (breakout or vol_ratio >= 1.25))) and early_trend_ok and
             common_ok and vol_ratio >= 1.05 and
             (flow["cmf"] is None or flow["cmf"] > -0.25) and
             (flow["mfi"] is None or flow["mfi"] >= 40))
    entry = float(c.iloc[i])
    atr_value = float(atr.iloc[i])
    support = detect_support_retest(df, atr_value, float(vwap.iloc[i]),
                                    float(rr.iloc[i]), vol_ratio)
    approach = None if support is not None else detect_support_approach(
        df, atr_value, vol_ratio, float(rr.iloc[i]))
    range_breakout = detect_range_breakout(
        df, atr_value, float(vwap.iloc[i]), float(rr.iloc[i]), vol_ratio)
    if not confirmed and not early and support is None and approach is None and range_breakout is None:
        return None
    stop = entry - 1.3 * atr_value
    emergency_stop = entry - 2.2 * atr_value
    target = entry + 2.0 * atr_value
    signal_type = "AL" if confirmed else "TAKIP"
    if not confirmed and range_breakout is not None:
        signal_type = "PATLAMA"
        stop = min(entry - 1.0 * atr_value, range_breakout["range_high"] - 0.25 * atr_value)
        emergency_stop = min(entry - 1.8 * atr_value, range_breakout["range_low"] - 0.20 * atr_value)
        target = entry + 1.8 * max(entry - stop, 0.01)
    elif not confirmed and support is not None:
        signal_type = "DESTEK"
        stop = support["stop"]
        emergency_stop = support["level"] - max(1.1 * atr_value, support["level"] * 0.007)
        target = support["target"]
    elif not confirmed and approach is not None:
        signal_type = "DESTEK_YAKLASIM"
        stop = approach["level"] - max(0.60 * atr_value, approach["level"] * 0.004)
        emergency_stop = approach["level"] - max(1.1 * atr_value, approach["level"] * 0.007)
        target = entry + 1.5 * max(entry - stop, 0.01)
    if stop <= 0 or emergency_stop <= 0 or target <= entry:
        return None
    return {"entry": entry, "stop": stop, "emergency_stop": emergency_stop,
            "target": target, "rsi": float(rr.iloc[i]),
            "volume_ratio": vol_ratio, "time": df.index[i].isoformat(),
            "atr": atr_value, "flow": flow, "support": support,
            "signal_type": signal_type, "support_approach": approach,
            "range_breakout": range_breakout}
def rank_signal(signal):
    """Heuristic 0-100 shortlist score; not a probability or validated trading edge."""
    rsi_value = float(signal.get("rsi", 50))
    # Momentum is preferred in the middle range; stretched RSI is penalized.
    rsi_points = max(0.0, 100.0 - abs(rsi_value - 62.0) * 2.4)
    volume_points = min(100.0, max(0.0, (float(signal.get("volume_ratio", 0)) - 1.0) * 35.0))
    flow_points = float(signal.get("flow", {}).get("flow_score", 50.0))
    support = signal.get("support")
    support_points = min(100.0, 45.0 + 18.0 * max(0, int(support.get("touches", 0)) - 1)) if support else 35.0
    # Penalize wide risk and reward/risk below 1.5; do not reward a distant target blindly.
    entry = float(signal.get("entry", 0))
    stop = float(signal.get("stop", 0))
    target = float(signal.get("target", 0))
    risk_pct = ((entry - stop) / entry * 100.0) if entry > 0 else 100.0
    rr = ((target - entry) / (entry - stop)) if entry > stop > 0 else 0.0
    risk_points = max(0.0, 100.0 - risk_pct * 22.0)
    rr_points = min(100.0, max(0.0, rr * 40.0))
    type_adjustment = {"AL": 8.0, "DESTEK": 4.0, "TAKIP": -8.0, "DESTEK_YAKLASIM": -6.0, "PATLAMA": 5.0}.get(signal.get("signal_type"), 0.0)
    score = (0.22 * rsi_points + 0.20 * volume_points + 0.24 * flow_points
             + 0.12 * support_points + 0.10 * risk_points + 0.12 * rr_points
             + type_adjustment)
    # High RSI is a chase-risk flag, especially for early-watch alerts.
    if rsi_value >= 75:
        score -= 12.0
    return round(max(0.0, min(100.0, score)), 1)


def download_with_retry(*args, **kwargs):
    last_error = None
    for attempt in range(3):
        try:
            result = yf.download(*args, **kwargs)
            if result is not None and not result.empty:
                return result
            last_error = RuntimeError("Yahoo boş veri döndürdü")
        except Exception as exc:
            last_error = exc
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Yahoo veri isteği 3 denemede başarısız: {last_error}")

def main():
    now = datetime.now(TZ)
    print("BIST 5dk AL-SAT taraması:", now.isoformat())
    print("Tetikleyici: zamanlanmış veya kod güncellemesi; son kapanmış 5dk mumlar kullanılacak.")
    if now.weekday() >= 5 or not (now.hour > 9 or (now.hour == 9 and now.minute >= 55)) or now.hour >= 18:
        print("BIST işlem penceresi dışında; tarama yapılmadı.")
        return
    state, sha, headers = get_state()
    active = state.get("active")
    symbols = sorted({str(x).strip().upper() for x in pykap.bist_company_list()
                      if re.fullmatch(r"[A-Z0-9]{3,6}", str(x).strip().upper())})
    if len(symbols) < 100:
        raise RuntimeError(f"BIST pay listesi eksik: {len(symbols)}")
    print("BIST evreni:", len(symbols))
    latest_prices = {}
    latest_bars = {}
    candidates = []
    breadth_rows = []
    breadth_positive = 0
    breadth_positive_volume = 0
    breadth_evaluated = 0
    failed = []
    batch_stats = []
    benchmark = None
    tralt_report = None
    for index_symbol in ("XU100.IS", "^XU100"):
        try:
            index_data = download_with_retry(index_symbol, period="5d", interval="5m",
                                     auto_adjust=True, progress=False, timeout=25)
            index_frame = get_symbol_frame(index_data, index_symbol, 1)
            benchmark = prepare_closed(index_frame, now)
            if benchmark is not None and not benchmark.empty:
                print("BIST100 5dk karşılaştırma verisi:", index_symbol)
                break
            benchmark = None
        except Exception as e:
            print("Endeks sembolü alınamadı:", index_symbol, str(e))
            benchmark = None
    if benchmark is None:
        print("BIST100 5dk verisi yok; göreceli güç nötr kabul edilecek.")
    # Smaller sequential batches reduce Yahoo throttling and make partial failures isolated.
    batch_size = 35
    for start in range(0, len(symbols), batch_size):
        group = symbols[start:start+batch_size]
        try:
            data = download_with_retry([x+".IS" for x in group], period="5d", interval="5m",
                               auto_adjust=True, group_by="ticker", threads=True,
                               progress=False, timeout=25)
        except Exception as e:
            print("Paket hatası", str(e))
            failed.extend(group)
            continue
        if data is None or data.empty:
            print("BATCH BOS", start, group[0], group[-1])
            failed.extend(group)
            continue
        batch_ok = 0
        batch_stale = 0
        batch_missing = 0
        for code in group:
            sym = code + ".IS"
            try:
                frame = get_symbol_frame(data, sym, len(group))
                frame = prepare_closed(frame, now)
                if frame is None or frame.empty:
                    # Batch response can omit an individual ticker; retry that ticker alone.
                    try:
                        single = download_with_retry(sym, period="5d", interval="5m",
                                                     auto_adjust=True, progress=False, timeout=25)
                        frame = prepare_closed(get_symbol_frame(single, sym, 1), now)
                    except Exception as exc:
                        print("Tekil veri tekrar hatası", code, str(exc))
                if frame is None or frame.empty:
                    batch_missing += 1
                    failed.append(code)
                    continue
                last_time = frame.index[-1]
                if last_time.date() != now.date() or (now - last_time.to_pydatetime()) > timedelta(minutes=10):
                    batch_stale += 1
                    failed.append(code)
                    continue
                batch_ok += 1
                latest_prices[code] = float(frame["Close"].iloc[-1])
                latest_bars[code] = {"close": float(frame["Close"].iloc[-1]),
                                     "low": float(frame["Low"].iloc[-1]),
                                     "high": float(frame["High"].iloc[-1]),
                                     "time": last_time.isoformat()}
                today_frame = frame[frame.index.date == now.date()]
                if len(today_frame) >= 3:
                    day_open = float(today_frame["Open"].iloc[0])
                    day_last = float(today_frame["Close"].iloc[-1])
                    day_change = (day_last / day_open - 1.0) * 100.0 if day_open > 0 else 0.0
                    daily_volume = float(today_frame["Volume"].fillna(0).sum())
                    daily_history = frame["Volume"].fillna(0).groupby(frame.index.date).sum()
                    previous_days = daily_history[daily_history.index < now.date()].tail(4)
                    if len(previous_days) >= 2 and float(previous_days.mean()) > 0:
                        elapsed_minutes = max(5.0, min(480.0, now.hour * 60 + now.minute - 600))
                        expected_fraction = elapsed_minutes / 480.0
                        relative_volume = daily_volume / float(previous_days.mean()) / expected_fraction
                        breadth_evaluated += 1
                        if day_change > 0:
                            breadth_positive += 1
                        if day_change >= 0.25 and relative_volume >= 1.20:
                            breadth_positive_volume += 1
                            today_high = float(today_frame["High"].max())
                            today_low = float(today_frame["Low"].min())
                            range_size = max(today_high - today_low, 1e-9)
                            close_strength = (day_last - today_low) / range_size
                            breadth_rows.append({
                                "symbol": code, "price": day_last, "change": day_change,
                                "volume_ratio": relative_volume, "close_strength": close_strength
                            })
                sig = make_signal(frame, benchmark=benchmark)
                if code == "TRALT":
                    close_series = frame["Close"].astype(float)
                    high_series = frame["High"].astype(float)
                    low_series = frame["Low"].astype(float)
                    volume_series = frame["Volume"].fillna(0).astype(float)
                    typical_price = (high_series + low_series + close_series) / 3
                    day_key = pd.Series(frame.index.date, index=frame.index)
                    day_vwap = ((typical_price * volume_series).groupby(day_key).cumsum()
                                / volume_series.groupby(day_key).cumsum().replace(0, float("nan")))
                    today = frame[frame.index.date == now.date()]
                    day_change = None
                    if len(today) >= 2 and float(today["Open"].iloc[0]) > 0:
                        day_change = (float(today["Close"].iloc[-1]) / float(today["Open"].iloc[0]) - 1) * 100
                    avg_bar_volume = float(volume_series.iloc[-21:-1].mean()) if len(volume_series) >= 21 else 0
                    bar_volume_ratio = float(volume_series.iloc[-1] / avg_bar_volume) if avg_bar_volume > 0 else 0
                    signal_type = sig.get("signal_type") if sig else "SİNYAL YOK"
                    support_info = (sig or {}).get("support") or (sig or {}).get("support_approach")
                    tralt_report = {
                        "price": float(close_series.iloc[-1]),
                        "time": frame.index[-1].strftime("%H:%M"),
                        "change": day_change,
                        "rsi": float(rsi(close_series).iloc[-1]),
                        "vwap": float(day_vwap.iloc[-1]) if pd.notna(day_vwap.iloc[-1]) else None,
                        "volume_ratio": bar_volume_ratio,
                        "ema9": float(close_series.ewm(span=9, adjust=False).mean().iloc[-1]),
                        "ema21": float(close_series.ewm(span=21, adjust=False).mean().iloc[-1]),
                        "signal_type": signal_type,
                        "signal": sig,
                        "support_info": support_info
                    }
                if sig:
                    sig["symbol"] = code
                    candidates.append(sig)
            except Exception as e:
                print("Sembol hatası", code, str(e))
                failed.append(code)
        batch_stats.append((start, batch_ok, batch_missing, batch_stale))
        print(f"BATCH OZET start={start} fiyat={batch_ok} kolon_yok={batch_missing} eski_veri={batch_stale}")
        time.sleep(0.2)

    print("BATCH TOPLAM:", batch_stats)
    breadth_rows.sort(key=lambda x: (x["volume_ratio"], x["change"], x["close_strength"]), reverse=True)
    print(
        f"GENİŞ PİYASA TARAMASI: fiyat verisi={len(latest_prices)}, "
        f"hacim karşılaştırması={breadth_evaluated}, yükselen={breadth_positive}, "
        f"yükselen+hacim teyitli={breadth_positive_volume}"
    )
    last_breadth = state.get("last_breadth_update")
    send_breadth = True
    if last_breadth:
        try:
            previous_breadth_time = datetime.fromisoformat(last_breadth)
            if previous_breadth_time.tzinfo is None:
                previous_breadth_time = previous_breadth_time.replace(tzinfo=TZ)
            send_breadth = (now - previous_breadth_time) >= timedelta(minutes=15)
        except Exception:
            send_breadth = True
    if send_breadth:
        breadth_message = (
            "BIST GENİŞ HACİM TARAMASI\\n"
            f"Saat: {now.strftime('%d.%m.%Y %H:%M')}\\n"
            f"Güncel fiyatı alınan: {len(latest_prices)} | Hacim kıyaslaması yapılabilen: {breadth_evaluated}\\n"
            f"Artıda olan: {breadth_positive} | Artıda + güçlü hacim (>=1.20x): {breadth_positive_volume}\\n"
            "Hacim oranı, günün bu saatine göre geçmiş 4 seansın ortalama hacim temposuna normalize edilmiştir.\\n\\n"
        )
        if breadth_rows:
            breadth_message += "ÖNE ÇIKANLAR (en fazla 10):\\n"
            for item in breadth_rows[:10]:
                breadth_message += (
                    f"{item['symbol']} | {item['price']:.2f} TL | +%{item['change']:.2f} | "
                    f"Hacim temposu {item['volume_ratio']:.2f}x | Kapanış gücü %{item['close_strength'] * 100:.0f}\\n"
                )
        else:
            breadth_message += "Şu an +%0.25 ve üzeri fiyat artışıyla 1.20x hacim temposunu birlikte sağlayan sembol yok.\\n"
        breadth_message += (
            f"Veri alınamayan sembol: {len(set(failed))}. Yahoo 5dk verisi gecikmeli/eksik olabilir; "
            "bu liste AL emri değildir, Midas fiyatını teyit et."
        )
        telegram(breadth_message)
        state["last_breadth_update"] = now.isoformat()
    # Send a focused TRALT diagnostic separately from general BIST candidate alerts.
    last_tralt = state.get("last_tralt_update")
    send_tralt = True
    if last_tralt:
        try:
            previous_tralt_time = datetime.fromisoformat(last_tralt)
            if previous_tralt_time.tzinfo is None:
                previous_tralt_time = previous_tralt_time.replace(tzinfo=TZ)
            send_tralt = (now - previous_tralt_time) >= timedelta(minutes=15)
        except Exception:
            send_tralt = True
    if tralt_report and send_tralt:
        report = tralt_report
        change_text = f"{report['change']:+.2f}%" if report["change"] is not None else "veri yok"
        vwap_text = f"{report['vwap']:.2f} TL" if report["vwap"] is not None else "veri yok"
        signal = report["signal"]
        if signal:
            signal_line = f"SİNYAL: {signal['signal_type']} | Giriş referansı {signal['entry']:.2f} TL | Hedef {signal['target']:.2f} TL | Stop {signal['stop']:.2f} TL"
            if signal.get("support"):
                signal_line += f" | Destek {signal['support']['level']:.2f} TL"
            elif signal.get("support_approach"):
                signal_line += f" | Yakın destek {signal['support_approach']['level']:.2f} TL"
        else:
            signal_line = "SİNYAL: Mevcut kurallara göre AL / DESTEK / KIRILIM teyidi oluşmadı."
        support_info = report.get("support_info")
        support_line = f"Destek bölgesi: {support_info['level']:.2f} TL ({support_info['touches']} ayrı test)" if support_info else "Tekrarlı test edilmiş destek bölgesi teyit edilemedi."
        telegram(
            f"🎯 TRALT ÖZEL KONTROL | {now.strftime('%d.%m.%Y %H:%M')}\n"
            f"Son kapanmış 5dk mum: {report['time']} | Fiyat: {report['price']:.2f} TL | Günlük değişim: {change_text}\n"
            f"RSI: {report['rsi']:.1f} | 5dk hacim / önceki 20 mum ort.: {report['volume_ratio']:.2f}x\n"
            f"VWAP: {vwap_text} | EMA9: {report['ema9']:.2f} | EMA21: {report['ema21']:.2f}\n"
            f"{support_line}\n{signal_line}\n"
            "Bu rapor Yahoo 5dk verisine dayanır; gecikme/eksik veri olabilir. Midas fiyatını esas al; otomatik emir değildir."
        )
        state["last_tralt_update"] = now.isoformat()
    # Track the one active reference signal; user still places orders manually in Midas.
    if active:
        code = active["symbol"]
        bar = latest_bars.get(code)
        if bar is not None:
            close_price = float(bar["close"])
            bar_low = float(bar["low"])
            bar_high = float(bar["high"])
            normal_stop = float(active["stop"])
            emergency_stop = float(active.get("emergency_stop", float(active["entry"]) - 2.2 * float(active.get("atr", 0))))
            target_price = float(active["target"])
            reason = None
            if close_price <= normal_stop:
                reason = "5 dakikalık mum stop altında KAPANDI (kapanış onaylı stop)"
            elif emergency_stop > 0 and bar_low <= emergency_stop:
                reason = "ACİL ZARAR KES: mumun en düşüğü acil stop seviyesine değdi"
            elif bar_high >= target_price:
                reason = "HEDEF seviyesine temas"
            if reason:
                telegram(f"REFERANS SİNYAL DURUMU - {code}\nSon kapanış: {close_price:.2f} TL\nMum en düşük/en yüksek: {bar_low:.2f} / {bar_high:.2f} TL\nReferans stop: {normal_stop:.2f} TL\nReferans acil stop: {emergency_stop:.2f} TL\nReferans hedef: {target_price:.2f} TL\nDurum: {reason}\nReferans giriş: {float(active['entry']):.2f} TL\nÖNEMLİ: Bu bir SAT/ÇIKIŞ emri veya kişisel pozisyon bildirimi değildir. Sistemde Midas alım teyidi yoktur; yalnızca izlenen teknik seviyeye temas/kapanış bilgisidir. Kararı kendin ver.")
                state["active"] = None
                active = None

    confirmed_candidates = [x for x in candidates if x["signal_type"] == "AL"]
    support_candidates = [x for x in candidates if x["signal_type"] == "DESTEK"]
    watch_candidates = [x for x in candidates if x["signal_type"] == "TAKIP"]
    for candidate in candidates:
        candidate["rank_score"] = rank_signal(candidate)
    # One comparable shortlist score across signal types; type adjustment preserves
    # preference for confirmed AL over support reaction and early watch.
    sinyal_onceligi = {"AL": 0, "PATLAMA": 1, "DESTEK_YAKLASIM": 2, "DESTEK": 3, "TAKIP": 4}
    ranked_candidates = sorted(
        candidates,
        key=lambda x: (sinyal_onceligi.get(x["signal_type"], 9), -x["rank_score"])
    )
    print("SINYAL SIRALAMASI:", [(x["symbol"], x["signal_type"], x["rank_score"]) for x in ranked_candidates])
    sent = 0
    for s in ranked_candidates:
        if sent >= 3:
            break
        code = s["symbol"]
        if s["signal_type"] == "AL":
            if state["last_signal"].get(code) == s["time"]:
                continue
            flow = s["flow"]
            cmf_text = f"{flow['cmf']:.3f}" if flow["cmf"] is not None else "veri yok"
            mfi_text = f"{flow['mfi']:.1f}" if flow["mfi"] is not None else "veri yok"
            rs_text = f"%{flow['relative_strength']:.2f}" if flow["relative_strength"] is not None else "veri yok"
            obv_text = "yukarı" if flow["obv_up"] else ("aşağı" if flow["obv_up"] is False else "veri yok")
            telegram(f"🟢 GÜN İÇİ AL ADAYI | {code}\nNE YAPMALI? Yalnızca gün içi işlem planı olarak değerlendir; fiyat kaçtıysa kovalamayın.\nReferans: {s['entry']:.2f} TL | Hedef: {s['target']:.2f} TL\nNormal stop: {s['stop']:.2f} TL (5dk kapanış) | Acil stop: {s['emergency_stop']:.2f} TL\nPuan: {s['rank_score']:.1f}/100 | RSI: {s['rsi']:.1f} | Hacim: {s['volume_ratio']:.2f}x\nPara akışı: {flow['flow_score']:.1f}/100 | CMF: {cmf_text} | MFI: {mfi_text}\nOBV: {obv_text} | BIST100 farkı: {rs_text}\nNeden? 5dk momentum, 15dk trend, VWAP ve hacim teyidi. GECE TAŞIMA ONAYI DEĞİLDİR; bunun için akşam taraması ayrıca onay vermeli.")
            state["last_signal"][code] = s["time"]
            if state.get("active") is None:
                state["active"] = s
        elif s["signal_type"] == "DESTEK":
            if state["last_watch"].get(code) == s["time"]:
                continue
            support = s["support"]
            telegram(f"🟡 DESTEK TEPKİSİ TAKİBİ | {code}\nKARAR: OTOMATİK AL DEĞİL — yalnızca gün içi tepki adayı.\nReferans fiyat: {s['entry']:.2f} TL (üst sınır: {s['entry'] * 1.003:.2f} TL). Üstüne çıkarsa KOVALAMA.\nHedef: {s['target']:.2f} TL\nİzleme stopu: {s['stop']:.2f} TL | Acil stop: {s['emergency_stop']:.2f} TL\nDestek: {support['level']:.2f} TL | Önceki test: {support['touches']} | Puan: {s['rank_score']:.1f}/100\nİPTAL: 5dk mum destek altında kapanırsa adayı sil. Bu sinyal ertesi güne taşıma onayı değildir; akşam taraması ayrıca değerlendirmelidir.")
            state["last_watch"][code] = s["time"]
        elif s["signal_type"] == "PATLAMA":
            if state["last_signal"].get(code) == s["time"]:
                continue
            rb = s["range_breakout"]
            telegram(f"🚀 HACİMLİ KIRILIM | {code}\nKARAR: KIRILIM AL ADAYI — sadece kapanış teyidiyle değerlendir.\nReferans: {s['entry']:.2f} TL | Üst alım sınırı: {s['entry'] * 1.003:.2f} TL\nHedef: {s['target']:.2f} TL | Stop: {s['stop']:.2f} TL | Acil stop: {s['emergency_stop']:.2f} TL\nYatay bant: {rb['range_low']:.2f}–{rb['range_high']:.2f} TL (%{rb['band_pct']:.2f})\nHacim: {s['volume_ratio']:.2f}x | RSI: {s['rsi']:.1f} | Puan: {s['rank_score']:.1f}/100\nİPTAL: Fiyat üst alım sınırını aştıysa kovalamayın; kırılım seviyesi altına kapanışta işlemden vazgeçin.")
            state["last_signal"][code] = s["time"]
            if state.get("active") is None:
                state["active"] = s
        elif s["signal_type"] == "DESTEK_YAKLASIM":
            if state["last_watch"].get(code) == s["time"]:
                continue
            approach = s["support_approach"]
            telegram(f"🔵 DESTEĞE YAKLAŞTI | {code}\nNE YAPMALI? ŞİMDİ ALMA. Destekte 5dk yukarı dönüş ve hacim artışı bekle.\nSon kapanış: {s['entry']:.2f} TL | Destek: {approach['level']:.2f} TL\nDesteğe uzaklık: %{approach['distance_pct']:.2f} | Önceki test: {approach['touches']}\nYaklaşık risk seviyesi: {s['stop']:.2f} TL | Puan: {s['rank_score']:.1f}/100\nBu erken uyarıdır; tepki ve AL teyidi henüz yok. Destek kırılırsa işlem düşünme.")
            state["last_watch"][code] = s["time"]
        else:
            if state["last_watch"].get(code) == s["time"]:
                continue
            telegram(f"🟠 ERKEN TAKİP | {code}\nNE YAPMALI? İzleme listene al; 15dk trend ve yeni 5dk kapanış teyidi gelmeden ALMA.\nSon kapanış: {s['entry']:.2f} TL | İzleme hedefi: {s['target']:.2f} TL\nZayıflama seviyesi: {s['stop']:.2f} TL\nPuan: {s['rank_score']:.1f}/100 | RSI: {s['rsi']:.1f} | Hacim: {s['volume_ratio']:.2f}x\nMomentum erken aşamada; bu AL sinyali değildir.")
            state["last_watch"][code] = s["time"]
        sent += 1
    if sent == 0:
        print(f"Yeni bildirim yok. AL adayı={len(confirmed_candidates)}, erken takip={len(watch_candidates)}; mevcut mumlar daha önce bildirildi veya koşullar oluşmadı.")
    print(f"Değerlendirilen fiyat: {len(latest_prices)} | veri alınamayan: {len(set(failed))} | aday: {len(candidates)}")
    save_state(state, sha, headers)

if __name__ == "__main__":
    main()
