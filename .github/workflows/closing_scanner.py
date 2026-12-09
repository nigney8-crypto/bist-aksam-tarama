import os
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
import pykap

from flow_metrics import money_flow_metrics

TZ = ZoneInfo("Europe/Istanbul")


def telegram(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Telegram secrets eksik.")
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": message},
        timeout=25,
    )
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(result.get("description", "Telegram mesajı gönderilemedi."))
    print("Telegram gönderimi başarılı.")


def symbols_from_kap():
    codes = pykap.bist_company_list()
    symbols = sorted({
        str(code).strip().upper()
        for code in codes
        if re.fullmatch(r"[A-Z0-9]{3,6}", str(code).strip().upper())
    })
    if len(symbols) < 100:
        raise RuntimeError(f"KAP pay listesi eksik: {len(symbols)} sembol.")
    return symbols


def extract_frame(data, symbol, batch_size):
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        for level in range(data.columns.nlevels):
            values = [str(x).strip().upper() for x in data.columns.get_level_values(level)]
            if symbol.upper() in values:
                try:
                    frame = data.xs(symbol.upper(), axis=1, level=level, drop_level=True).copy()
                    if isinstance(frame.columns, pd.MultiIndex):
                        frame.columns = frame.columns.get_level_values(-1)
                    frame.columns = [str(x).strip().title() for x in frame.columns]
                    return frame
                except Exception:
                    return None
        return None
    if batch_size == 1:
        frame = data.copy()
        frame.columns = [str(x).strip().title() for x in frame.columns]
        return frame
    return None


def download_batch(tickers):
    last_error = None
    for attempt in range(3):
        try:
            data = yf.download(
                tickers=tickers,
                period="10d",
                interval="5m",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
                timeout=30,
            )
            if data is not None and not data.empty:
                return data
            last_error = "Yahoo boş veri döndürdü"
        except Exception as exc:
            last_error = str(exc)
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"5dk veri 3 denemede alınamadı: {last_error}")


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    result = 100 - 100 / (1 + rs)
    result = result.mask((loss == 0) & (gain > 0), 100)
    result = result.mask((loss == 0) & (gain == 0), 50)
    return result


def prepare_frame(frame, now):
    if frame is None or frame.empty:
        return None
    frame = frame.copy()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    frame.index = frame.index.tz_convert(TZ)
    cutoff = pd.Timestamp(now - timedelta(seconds=45))
    frame = frame[frame.index + pd.Timedelta(minutes=5) <= cutoff]
    needed = {"Open", "High", "Low", "Close", "Volume"}
    if not needed.issubset(frame.columns):
        return None
    return frame.dropna(subset=["Open", "High", "Low", "Close"])


def score_symbol(frame, now, skip_counts=None):
    def skip(reason):
        if skip_counts is not None:
            skip_counts[reason] = skip_counts.get(reason, 0) + 1
        return None

    if frame is None or len(frame) < 30:
        return skip("yetersiz toplam 5dk veri")
    today = frame[frame.index.date == now.date()].copy()
    if len(today) < 8:
        return skip("bugünkü 5dk mum sayısı 8'den az")
    last_time = today.index[-1]
    if (now - last_time.to_pydatetime()) > timedelta(minutes=20):
        return skip("son 5dk veri 20 dakikadan eski")

    close = today["Close"].astype(float)
    high = today["High"].astype(float)
    low = today["Low"].astype(float)
    volume = today["Volume"].fillna(0).astype(float)
    price = float(close.iloc[-1])
    if price <= 0:
        return None

    day_open = float(today["Open"].iloc[0])
    day_change = (price / day_open - 1) * 100 if day_open > 0 else 0
    day_high = float(high.max())
    day_low = float(low.min())
    day_range = max(day_high - day_low, 1e-9)
    close_position = (price - day_low) / day_range

    # Son tamamlanan seanslardan hacim, likidite ve çok günlük yön bağlamı.
    prior = frame[frame.index.date < now.date()].copy()
    daily = prior.groupby(prior.index.date).agg(
        close=("Close", "last"), high=("High", "max"),
        volume=("Volume", "sum")
    )
    daily["turnover"] = daily["close"] * daily["volume"]
    previous_volumes = daily["volume"].tail(4)
    if len(previous_volumes) < 1 or float(previous_volumes.mean()) <= 0:
        return skip("önceki seans hacmi yok")
    avg_turnover = float(daily["turnover"].tail(3).mean()) if len(daily) >= 1 else 0.0
    # Çok düşük likiditeyi dışarıda bırak; 10 mn TL eşiği fazla sertti.
    if avg_turnover < 1_000_000:
        return skip("ortalama TL hacmi 1 milyon altı")
    elapsed = max(30, min(480, now.hour * 60 + now.minute - 600))
    volume_ratio = float(volume.sum()) / float(previous_volumes.mean()) / (elapsed / 480)
    previous_bar_median = float(volume.iloc[-21:-1].median()) if len(volume) >= 21 else 0
    bar_volume_ratio = float(volume.iloc[-1] / previous_bar_median) if previous_bar_median > 0 else 0

    daily_return_3 = 0.0
    daily_trend = False
    prior_high_3 = float(daily["high"].tail(3).max()) if len(daily) >= 2 else day_high
    if len(daily) >= 3:
        first_close = float(daily["close"].iloc[-3])
        last_close = float(daily["close"].iloc[-1])
        daily_return_3 = (last_close / first_close - 1) * 100 if first_close > 0 else 0.0
        daily_trend = last_close >= first_close and last_close >= float(daily["close"].iloc[-2])

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    rsi_value = float(rsi(close).iloc[-1])
    typical = (high + low + close) / 3
    vwap = float((typical * volume).sum() / max(float(volume.sum()), 1))
    above_vwap = price > vwap
    trend5 = above_vwap and ema9.iloc[-1] > ema21.iloc[-1] and ema9.iloc[-1] > ema9.iloc[-2]
    last_bar_range = max(float(high.iloc[-1] - low.iloc[-1]), 1e-9)
    last_bar_position = (price - float(low.iloc[-1])) / last_bar_range
    higher_lows = bool(low.iloc[-3] <= low.iloc[-2] <= low.iloc[-1]) if len(low) >= 3 else False
    candle_pressure = last_bar_position >= 0.70 and (float(close.iloc[-1]) >= float(today["Open"].iloc[-1]) or higher_lows)

    bars15 = today.resample("15min", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    bars15 = bars15[bars15.index + pd.Timedelta(minutes=15) <= pd.Timestamp(now - timedelta(seconds=45))]
    trend15 = False
    if len(bars15) >= 20:
        c15 = bars15["Close"].astype(float)
        e8 = c15.ewm(span=8, adjust=False).mean()
        e20 = c15.ewm(span=20, adjust=False).mean()
        trend15 = bool(e8.iloc[-1] > e20.iloc[-1] and c15.iloc[-1] > e8.iloc[-1])

    flow = money_flow_metrics(today, lookback=20)
    prior_high = float(high.iloc[-13:-1].max()) if len(high) >= 13 else float(high.iloc[:-1].max())
    intraday_breakout = price >= prior_high * 0.999
    multi_day_breakout = price >= prior_high_3 * 0.995
    breakout = intraday_breakout or multi_day_breakout
    flow_score = float(flow.get("flow_score", 50))

    # Sinyal koşullarını sert eleme kapısı olmaktan çıkarıp puan cezasına dönüştür.
    # Böylece her gün en iyi adaylar sıralanır; zayıf olanlar düşük güven etiketi alır.
    if day_change < -8.0 or day_change > 15.0:
        return skip("günlük değişim aralık dışında")
    if volume_ratio < 0.05 or close_position < 0.02 or rsi_value < 15 or rsi_value > 98:
        return skip("hacim/kapanış/RSI alt-üst sınırı")

    # Puanlar toplamı yaklaşık 100: tek indikatör yerine farklı teyitleri birleştirir.
    if 0.5 <= day_change <= 3.5:
        momentum_points = 15
    elif 0 <= day_change < 0.5:
        momentum_points = 10 + day_change * 10
    elif 3.5 < day_change <= 5.5:
        momentum_points = max(3, 15 - (day_change - 3.5) * 5)
    else:
        momentum_points = max(0, 5 - abs(day_change - 5.5) * 1.5)

    volume_points = min(15, max(0, volume_ratio / 1.5 * 15))
    close_points = min(10, max(0, close_position * 10))
    trend_points = 15 if trend5 else 5
    trend15_points = 10 if trend15 else 0
    flow_points = min(10, max(0, flow_score * 0.10))
    breakout_points = 5 if breakout else 0
    daily_points = 10 if daily_trend else max(0, 5 + daily_return_3)
    liquidity_points = min(5, max(0, avg_turnover / 50_000_000 * 5))
    pressure_points = 5 if candle_pressure else 0
    score = (
        momentum_points + volume_points + close_points + trend_points
        + trend15_points + flow_points + breakout_points + daily_points
        + liquidity_points + pressure_points
    )

    if rsi_value >= 75:
        score -= 8
    if day_change >= 5.5:
        score -= 6
    if bar_volume_ratio < 0.7:
        score -= 5
    if daily_return_3 < -3:
        score -= 5
    if not above_vwap:
        score -= 8
    if volume_ratio < 0.45:
        score -= 8
    if close_position < 0.40:
        score -= 6
    if rsi_value < 38 or rsi_value > 84:
        score -= 5
    if day_change < -1.5 or day_change > 8.0:
        score -= 8
    if avg_turnover < 10_000_000:
        score -= 5

    return {
        "price": price,
        "change": day_change,
        "score": round(max(0, min(100, score)), 1),
        "volume_ratio": volume_ratio,
        "bar_volume_ratio": bar_volume_ratio,
        "rsi": rsi_value,
        "vwap": vwap,
        "close_position": close_position,
        "trend15": trend15,
        "breakout": breakout,
        "daily_trend": daily_trend,
        "daily_return_3": daily_return_3,
        "avg_turnover": avg_turnover,
        "candle_pressure": candle_pressure,
        "time": last_time.strftime("%H:%M"),
        "flow_score": flow_score,
    }


def main():
    now = datetime.now(TZ)
    if now.weekday() >= 5:
        print(f"Hafta sonu kapanış taraması yapılmadı: {now.isoformat()}")
        return

    # Hedef: karar mesajı 17:30 öncesinde gelsin. 17:15 verisini esas al.
    # Geç kalan çalıştırmada alım adayı üretme.
    hedef_zaman = now.replace(hour=17, minute=15, second=0, microsecond=0)
    if now < hedef_zaman:
        bekleme = (hedef_zaman - now).total_seconds()
        print(f"Kapanış taraması 17:15'e planlandı; {bekleme / 60:.1f} dakika beklenecek.")
        time.sleep(bekleme)
        now = datetime.now(TZ)

    if now.hour > 17 or (now.hour == 17 and now.minute > 25):
        print(f"17:25 sonrasında yeni alım adayı gönderilmedi: {now.isoformat()}")
        return
    scan_started_at = datetime.now(TZ)

    symbols = symbols_from_kap()
    print(f"KAP evreni: {len(symbols)} sembol")
    candidates = []
    failed = []
    evaluated = 0
    skip_counts = {}

    for start in range(0, len(symbols), 60):
        group = symbols[start:start + 60]
        tickers = [code + ".IS" for code in group]
        try:
            data = download_batch(tickers)
        except Exception as exc:
            print(f"Grup hatası {start}: {exc}")
            failed.extend(group)
            continue

        for code in group:
            frame = prepare_frame(extract_frame(data, code + ".IS", len(group)), now)
            if frame is None:
                failed.append(code)
                continue
            result = score_symbol(frame, now, skip_counts)
            if result is None:
                continue
            evaluated += 1
            result["symbol"] = code
            candidates.append(result)
        time.sleep(0.3)
        print(f"İlerleme: {min(start + len(group), len(symbols))}/{len(symbols)}")

    candidates.sort(key=lambda item: item["score"], reverse=True)
    # Yalnızca 58/100 ve üzeri güçlü adayları gönder; sayı üçü geçmez.
    selected = [item for item in candidates if item["score"] >= 58][:3]

    decision_at = datetime.now(TZ)
    late_result = decision_at.hour > 17 or (decision_at.hour == 17 and decision_at.minute >= 30)
    if late_result:
        selected = []

    message = (
        "BIST ERTESİ GÜN ADAY TARAMASI\\n"
        f"Tarama başlangıcı: {scan_started_at.strftime('%d.%m.%Y %H:%M:%S')}\\n"
        f"AL KARARI ÜRETİM SAATİ: {decision_at.strftime('%H:%M:%S')}\\n"
        f"Tarama tamamlandı: {decision_at.strftime('%H:%M:%S')}\\n"
        f"KAP evreni: {len(symbols)} | Adayı puanlanan: {evaluated} | Veri alınamayan: {len(set(failed))}\\n"
        f"Eleme nedenleri: {', '.join(f'{k}: {v}' for k, v in sorted(skip_counts.items(), key=lambda x: -x[1])[:5]) or 'yok'}\\n"
        "Sıralama: momentum + hacim + kapanış gücü + VWAP + 15dk trend + çok günlük yön + likidite\\n\\n"
    )
    if late_result:
        message += "TARAMA 17:30 SONRASINDA TAMAMLANDI. ZAMANINDA VERİ ÜRETİLEMEDİĞİ İÇİN BUGÜN ALIM ADAYI GÖNDERİLMEDİ.\n"
    elif not selected:
        message += "58 puan eşiğini geçen kapanış adayı yok. Zayıf hisseleri sırf 3 isim çıksın diye önermiyorum.\n"
    else:
        message += "ERTESİ GÜN İÇİN EN İYİ 3 SIRALAMA (teknik puan olasılık değildir):\n"
        message += "Güven etiketi: 58+ yüksek | 45-57.9 orta | 45 altı düşük. Düşük güvenli aday işlem zorunluluğu değildir.\n\n"
        for i, item in enumerate(selected, 1):
            confidence = "YÜKSEK" if item["score"] >= 58 else ("ORTA" if item["score"] >= 45 else "DÜŞÜK")
            flags = []
            flags.append("VWAP üstü")
            flags.append("15dk trend olumlu" if item["trend15"] else "15dk trend teyitsiz")
            flags.append("yakın tepe kırılımı" if item["breakout"] else "kırılım yok")
            flags.append("çok günlük yön olumlu" if item["daily_trend"] else "çok günlük yön zayıf")
            flags.append("son mum alıcı baskısı" if item["candle_pressure"] else "son mum teyidi yok")
            message += (
                f"{i}) {item['symbol']} | Referans: {item['price']:.2f} TL | Puan {item['score']}/100 | Güven: {confidence}\n"
                f"AL kararının dayandığı son 5dk mum: {item['time']}-{(datetime.strptime(item['time'], '%H:%M') + timedelta(minutes=5)).strftime('%H:%M')} | Karar saati: {decision_at.strftime('%H:%M:%S')}\\n"
                f"Referans hedefler: +%3 {item['price'] * 1.03:.2f} | +%5 {item['price'] * 1.05:.2f} | +%8 {item['price'] * 1.08:.2f} TL\n"
                f"Risk seviyesi (-%2.5): {item['price'] * 0.975:.2f} TL | Günlük değişim: %{item['change']:.2f}\n"
                f"Seans hacmi: {item['volume_ratio']:.2f}x | Son 5dk hacim: {item['bar_volume_ratio']:.2f}x | RSI: {item['rsi']:.1f}\n"
                f"VWAP: {item['vwap']:.2f} | Gün içi konum: %{item['close_position'] * 100:.0f}\n"
                f"3 seans getiri: %{item['daily_return_3']:.2f} | Ort. günlük TL hacim: {item['avg_turnover'] / 1_000_000:.1f} mn\n"
                f"Teyit: {', '.join(flags)} | Fiyat-hacim göstergesi: {item['flow_score']:.1f}/100\n\n"
            )
    message += (
        "ÖNEMLİ: Ücretsiz Yahoo 5dk verisi gecikmeli/eksik olabilir; emirden önce Midas fiyatını doğrula. Bu sistem gerçek AKD, kurum dağılımı veya takas verisi içermez; yalnızca fiyat-hacim göstergesi kullanır. "
        "Bu tarama AL emri, tavan tahmini veya getiri garantisi değildir. Açılışta gap oluşursa fiyat kovalanmaz."
    )
    telegram(message)
    print(message)


if __name__ == "__main__":
    main()
