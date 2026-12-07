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
        return {"active": None, "last_signal": {}}, None, h
    r.raise_for_status()
    obj = r.json()
    raw = base64.b64decode(obj["content"]).decode("utf-8")
    try:
        state = json.loads(raw)
    except Exception:
        state = {"active": None, "last_signal": {}}
    state.setdefault("active", None)
    state.setdefault("last_signal", {})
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
    return 100 - 100/(1 + up/dn.replace(0, float("nan")))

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

def make_signal(df, benchmark=None):
    if df is None or len(df) < 80:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)
    e9, e21 = c.ewm(span=9, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    rr = rsi(c)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    # Session VWAP, reset each Istanbul trading day.
    typical = (h + l + c) / 3
    day = pd.Series(df.index.date, index=df.index)
    pv = typical * v
    vwap = pv.groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, float("nan"))
    # Build 15-minute trend from the same 5-minute feed.
    bars15 = df.resample("15min", label="left", closed="left").agg(
        {"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
    # Exclude a still-forming 15-minute bar.
    bars15 = bars15[bars15.index + pd.Timedelta(minutes=15) <= df.index[-1] + pd.Timedelta(minutes=5)]
    if len(bars15) < 25:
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
    trend_ok = ema20_15.iloc[-1] > ema50_15.iloc[-1] and c15.iloc[-1] > ema20_15.iloc[-1]
    # Catch both fresh EMA crosses and continuing momentum / short-range breakouts.
    ema_rising = e9.iloc[i] > e9.iloc[i-1] > e9.iloc[i-2]
    price_momentum = c.iloc[i] > c.iloc[i-1] and c.iloc[i] > e9.iloc[i]
    prior_high = float(h.iloc[max(0, i-6):i].max())
    breakout = c.iloc[i] >= prior_high * 0.999
    continuation = e9.iloc[i] > e21.iloc[i] and ema_rising and price_momentum
    setup_ok = cross_up or (continuation and (breakout or vol_ratio >= 1.5))
    # Weak distribution pressure is filtered; missing index data stays neutral.
    flow_ok = ((flow["cmf"] is None or flow["cmf"] > -0.15) and
               (flow["mfi"] is None or flow["mfi"] >= 45) and
               (flow["relative_strength"] is None or flow["relative_strength"] >= -0.50))
    if not (setup_ok and trend_ok and c.iloc[i] > vwap.iloc[i] and
            50 <= rr.iloc[i] <= 78 and vol_ratio >= 1.15 and atr.iloc[i] > 0 and flow_ok):
        return None
    entry = float(c.iloc[i])
    stop = entry - 1.3 * float(atr.iloc[i])
    target = entry + 2.0 * float(atr.iloc[i])
    if stop <= 0:
        return None
    atr_value = float(atr.iloc[i])
    emergency_stop = entry - 2.2 * atr_value
    if emergency_stop <= 0:
        return None
    return {"entry": entry, "stop": stop, "emergency_stop": emergency_stop,
            "target": target, "rsi": float(rr.iloc[i]),
            "volume_ratio": vol_ratio, "time": df.index[i].isoformat(),
            "atr": atr_value, "flow": flow}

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
                      if re.fullmatch(r"[A-Z0-9]{3,6}", str(x).strip().upper())} | {"TRALT"})
    if len(symbols) < 100:
        raise RuntimeError(f"BIST pay listesi eksik: {len(symbols)}")
    print("BIST evreni:", len(symbols))
    latest_prices = {}
    latest_bars = {}
    candidates = []
    tralt_signal = None
    tralt_price = None
    tralt_bar_time = None
    tralt_data_failed = False
    failed = []
    batch_stats = []
    benchmark = None
    for index_symbol in ("XU100.IS", "^XU100"):
        try:
            index_data = yf.download(index_symbol, period="5d", interval="5m",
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
            data = yf.download([x+".IS" for x in group], period="5d", interval="5m",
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
                    batch_missing += 1
                    failed.append(code)
                    continue
                last_time = frame.index[-1]
                if last_time.date() != now.date() or (now - last_time.to_pydatetime()) > timedelta(minutes=10):
                    batch_stale += 1
                    failed.append(code)
                    if code == "TRALT":
                        tralt_data_failed = True
                        tralt_bar_time = last_time.strftime("%H:%M")
                    continue
                batch_ok += 1
                latest_prices[code] = float(frame["Close"].iloc[-1])
                if code == "TRALT":
                    tralt_price = float(frame["Close"].iloc[-1])
                    tralt_bar_time = last_time.strftime("%H:%M")
                latest_bars[code] = {"close": float(frame["Close"].iloc[-1]),
                                     "low": float(frame["Low"].iloc[-1]),
                                     "high": float(frame["High"].iloc[-1]),
                                     "time": last_time.isoformat()}
                sig = make_signal(frame, benchmark=benchmark)
                if code == "TRALT":
                    tralt_signal = sig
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
    # Always report the requested TRALT check separately, even when it is not an AL candidate.
    if tralt_price is not None:
        if tralt_signal:
            telegram(f"TRALT ÖZEL TARAMA - AL ADAYI\\n5dk kapanış: {tralt_signal['entry']:.2f} TL\\nHedef: {tralt_signal['target']:.2f} TL\\nNormal stop: {tralt_signal['stop']:.2f} TL\\nAcil stop: {tralt_signal['emergency_stop']:.2f} TL\\nRSI: {tralt_signal['rsi']:.1f} | Hacim: {tralt_signal['volume_ratio']:.2f}x\\nVeri saati: {tralt_bar_time}\\nBu teknik adaydır; kesin alım talimatı değildir.")
        else:
            telegram(f"TRALT ÖZEL TARAMA - ŞU AN AL SİNYALİ YOK\\nSon 5dk kapanış: {tralt_price:.2f} TL\\nVeri saati: {tralt_bar_time}\\nTRALT verisi alındı ancak EMA/momentum, 15dk trend, VWAP, RSI, hacim ve para akışı koşullarının tamamı birlikte oluşmadı. Peşinden alım yapılmaz.")
    else:
        if tralt_data_failed and tralt_bar_time:
            telegram(f"TRALT ÖZEL TARAMA - VERİ ESKİ, SİNYAL DEĞERLENDİRİLMEDİ\\nSon alınan mum: {tralt_bar_time}\\nVeri 10 dakikadan eski olduğu için AL/AL SİNYALİ YOK sonucu üretilmedi. Güncel veri bekleniyor.")
        else:
            telegram("TRALT ÖZEL TARAMA - 5dk veri alınamadı. Bu turda teknik değerlendirme yapılamadı.")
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

    if candidates:
        candidates.sort(key=lambda x: (x["flow"]["flow_score"], x["volume_ratio"], x["rsi"]), reverse=True)
        sent = 0
        for s in candidates:
            if sent >= 3:
                break
            if state["last_signal"].get(s["symbol"]) == s["time"]:
                continue
            flow = s["flow"]
            cmf_text = f"{flow['cmf']:.3f}" if flow["cmf"] is not None else "veri yok"
            mfi_text = f"{flow['mfi']:.1f}" if flow["mfi"] is not None else "veri yok"
            rs_text = f"%{flow['relative_strength']:.2f}" if flow["relative_strength"] is not None else "veri yok"
            obv_text = "yukarı" if flow["obv_up"] else ("aşağı" if flow["obv_up"] is False else "veri yok")
            telegram(f"AL ADAYI - {s['symbol']}\\n5dk kapanış referans fiyatı: {s['entry']:.2f} TL\\nHedef: {s['target']:.2f} TL\\nNormal stop (5dk kapanış onayı): {s['stop']:.2f} TL\\nAcil stop (mum içi temas): {s['emergency_stop']:.2f} TL\\nRSI: {s['rsi']:.1f}\\nHacim/önceki 20 mum: {s['volume_ratio']:.2f}x\\nTahmini alım baskısı: {flow['flow_score']:.1f}/100 | CMF: {cmf_text} | MFI: {mfi_text}\\nOBV eğilimi: {obv_text} | BIST100'e göre fark: {rs_text}\\nKurulum: yeni EMA kesişimi veya yükselen momentum/kısa tepe kırılımı + 15dk trend + VWAP + hacim teyidi.\\nÖNEMLİ: Bu teknik adaydır, kesin alım talimatı değildir. Fiyat kaçtıysa peşinden gitme.")
            state["last_signal"][s["symbol"]] = s["time"]
            if state.get("active") is None:
                state["active"] = s
            sent += 1
        if sent == 0:
            print("Bu mumlarda daha önce gönderilmiş aday var.")
    else:
        print("AL kriterlerine uyan sinyal yok.")
    print(f"Değerlendirilen fiyat: {len(latest_prices)} | veri alınamayan: {len(set(failed))} | aday: {len(candidates)}")
    save_state(state, sha, headers)

if __name__ == "__main__":
    main()
