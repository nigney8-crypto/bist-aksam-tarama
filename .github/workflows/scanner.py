import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import yfinance as yf
import pandas as pd
import pykap
from flow_metrics import money_flow_metrics

IST = ZoneInfo("Europe/Istanbul")

def bist_hisselerini_al():
    try:
        kodlar = pykap.bist_company_list()
        hisseler = sorted({str(k).strip().upper() for k in kodlar
                           if re.fullmatch(r"[A-Z0-9]{3,6}", str(k).strip().upper())})
        if len(hisseler) < 100:
            raise RuntimeError(f"KAP listesinden beklenenden az pay geldi: {len(hisseler)}")
        return hisseler
    except Exception as hata:
        raise RuntimeError(f"Güncel BIST pay listesi alınamadı; eksik listeyle tarama yapılmadı: {hata}")

def telegram(mesaj):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Telegram token veya chat ID eksik.")
    yanit = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat_id, "text": mesaj}, timeout=20)
    yanit.raise_for_status()
    sonuc = yanit.json()
    if not sonuc.get("ok"):
        raise RuntimeError(sonuc.get("description", "Telegram mesajı kabul etmedi."))
    print("Telegram mesajı başarıyla gönderildi.")

def rsi_hesapla(kapanis):
    fark = kapanis.diff()
    kazanc = fark.clip(lower=0)
    kayip = -fark.clip(upper=0)
    ort_kazanc = kazanc.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    ort_kayip = kayip.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = ort_kazanc / ort_kayip.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))

def aday_puani(degisim, hacim_orani, rsi, direnc_mesafe, sikisma, flow_score):
    # Bu puan olasılık değildir; teknik özellikleri sıralamak için kullanılan heuristiktir.
    hacim_puani = min(hacim_orani / 1.8, 1.0) * 25
    yakinlik_puani = max(0.0, 1.0 - abs(direnc_mesafe) / 4.0) * 20
    sikisma_puani = max(0.0, 1.0 - max(0.0, sikisma - 0.08) / 0.16) * 15
    rsi_puani = max(0.0, 1.0 - abs(rsi - 58.0) / 25.0) * 15
    momentum_puani = max(0.0, 1.0 - abs(degisim - 1.5) / 5.0) * 10
    para_akisi_puani = max(0.0, min(float(flow_score), 100.0)) * 0.15
    return round(hacim_puani + yakinlik_puani + sikisma_puani +
                 rsi_puani + momentum_puani + para_akisi_puani, 1)

def tara():
    simdi = datetime.now(IST)
    bugun = simdi.date()
    hisseler = bist_hisselerini_al()
    print(f"Güncel BIST pay listesi: {len(hisseler)} kod")

    adaylar, veri_alinamayan = [], []
    veri_degerlendirilen = 0
    benchmark = None

    for index_symbol in ("XU100.IS", "^XU100"):
        try:
            endeks = yf.download(index_symbol, period="3mo", interval="1d",
                                 auto_adjust=True, progress=False)
            if isinstance(endeks.columns, pd.MultiIndex):
                endeks = endeks.xs(index_symbol, axis=1, level=0)
            if endeks is not None and not endeks.empty:
                benchmark = endeks
                break
        except Exception as hata:
            print("Endeks verisi alınamadı:", str(hata))

    # 17:30 taramasında seansın yaklaşık %94'ü tamamlanmış olur.
    seans_dakikasi = max(30, min(480, (simdi.hour * 60 + simdi.minute) - 10 * 60))
    seans_orani = seans_dakikasi / 480.0

    for baslangic in range(0, len(hisseler), 35):
        grup = hisseler[baslangic:baslangic + 35]
        try:
            paket = yf.download(tickers=[h + ".IS" for h in grup], period="3mo",
                                interval="1d", auto_adjust=True, progress=False,
                                group_by="ticker", threads=True)
        except Exception as hata:
            print("Veri paketi hatası:", str(hata))
            veri_alinamayan.extend(grup)
            time.sleep(1)
            continue

        if paket is None or paket.empty:
            veri_alinamayan.extend(grup)
            time.sleep(1)
            continue

        for hisse in grup:
            sembol = hisse + ".IS"
            try:
                if isinstance(paket.columns, pd.MultiIndex):
                    if sembol not in paket.columns.get_level_values(0):
                        veri_alinamayan.append(hisse)
                        continue
                    veri = paket[sembol].copy()
                elif len(grup) == 1:
                    veri = paket.copy()
                else:
                    veri_alinamayan.append(hisse)
                    continue

                gerekli = {"Open", "High", "Low", "Close", "Volume"}
                if not gerekli.issubset(set(veri.columns)):
                    veri_alinamayan.append(hisse)
                    continue

                veri = veri.dropna(subset=["Close", "High", "Low", "Volume"])
                if len(veri) < 30:
                    veri_alinamayan.append(hisse)
                    continue

                # Kapanış öncesi güncel seans verisi yoksa eski veriyi aday gibi göstermiyoruz.
                son_tarih = pd.Timestamp(veri.index[-1]).date()
                if son_tarih != bugun:
                    veri_alinamayan.append(hisse)
                    continue

                kapanis = veri["Close"].astype(float)
                yuksek = veri["High"].astype(float)
                dusuk = veri["Low"].astype(float)
                hacim = veri["Volume"].astype(float)

                fiyat = float(kapanis.iloc[-1])
                onceki = float(kapanis.iloc[-2])
                if fiyat <= 0 or onceki <= 0:
                    veri_alinamayan.append(hisse)
                    continue

                degisim = (fiyat / onceki - 1.0) * 100.0
                ort_hacim = float(hacim.iloc[-21:-1].mean())
                if ort_hacim <= 0:
                    veri_alinamayan.append(hisse)
                    continue

                # Gün içi kısmi hacmi, seansın geçen süresine göre normalize et.
                hacim_orani = float(hacim.iloc[-1] / ort_hacim / seans_orani)
                sma20 = float(kapanis.rolling(20).mean().iloc[-1])
                sma20_once = float(kapanis.rolling(20).mean().iloc[-6])
                rsi = float(rsi_hesapla(kapanis).iloc[-1])
                onceki_direnc = float(yuksek.iloc[-21:-1].max())
                if onceki_direnc <= 0 or pd.isna(rsi) or pd.isna(sma20):
                    veri_alinamayan.append(hisse)
                    continue

                direnc_mesafe = (fiyat / onceki_direnc - 1.0) * 100.0
                gun_ici_zirve_uzaklik = (float(yuksek.iloc[-1]) - fiyat) / fiyat * 100.0
                son20_yuksek = float(yuksek.iloc[-20:].max())
                son20_dusuk = float(dusuk.iloc[-20:].min())
                sikisma = (son20_yuksek - son20_dusuk) / fiyat

                veri_degerlendirilen += 1

                # Ertesi gün için erken hazırlık: direnç çevresi + hacim + sıkışma.
                # Zaten aşırı yükselmiş hisseleri özellikle dışarıda bırak.
                if not (-1.0 <= degisim <= 4.5):
                    continue
                if hacim_orani < 1.10:
                    continue
                if fiyat <= sma20 or sma20 <= sma20_once:
                    continue
                if not (46 <= rsi <= 76):
                    continue
                if not (-3.0 <= direnc_mesafe <= 1.5):
                    continue
                if gun_ici_zirve_uzaklik > 2.0:
                    continue
                if sikisma > 0.22:
                    continue

                flow = money_flow_metrics(veri, benchmark=benchmark, lookback=20)
                puan = aday_puani(degisim, hacim_orani, rsi, direnc_mesafe,
                                  sikisma, flow.get("flow_score", 50))

                # Kapanışa yakın izleme/alım bölgesi; emir değildir.
                giris_alt = fiyat * 0.997
                giris_ust = fiyat * 1.003
                stop = fiyat * 0.975
                hedef1 = fiyat * 1.03
                hedef2 = fiyat * 1.05

                adaylar.append({
                    "hisse": hisse, "fiyat": fiyat, "degisim": degisim,
                    "hacim": hacim_orani, "rsi": rsi, "puan": puan,
                    "direnc": direnc_mesafe, "flow": flow,
                    "giris_alt": giris_alt, "giris_ust": giris_ust,
                    "stop": stop, "hedef1": hedef1, "hedef2": hedef2
                })
            except Exception as hata:
                print(hisse, "işleme hatası:", str(hata))
                veri_alinamayan.append(hisse)

        time.sleep(1)

    adaylar.sort(key=lambda x: x["puan"], reverse=True)
    secilenler = adaylar[:1]

    mesaj = (
        "BIST KAPANIŞ ÖNCESİ / ERTESİ GÜN ADAY TARAMASI\n"
        f"Tarih: {bugun.strftime('%d.%m.%Y')} | Saat: {simdi.strftime('%H:%M')}\n"
        f"Pay listesi: {len(hisseler)} | Güncel verisi değerlendirilen: {veri_degerlendirilen}\n"
        f"Verisi eksik/eski: {len(set(veri_alinamayan))}\n\n"
    )

    if not secilenler:
        mesaj += (
            "Bugün erken kırılım kriterlerine uyan güvenilir aday çıkmadı. "
            "Sırf 3 hisse göndermek için zayıf aday eklenmedi.\n"
        )
    else:
        mesaj += "TEK EN GÜÇLÜ KAPANIŞ ÖNCESİ / ERTESİ SABAH ADAYI (puan olasılık değildir):\n\n"
        for sira, s in enumerate(secilenler, 1):
            mesaj += (
                f"{sira}) {s['hisse']} | Teknik puan: {s['puan']}/100\n"
                f"Son fiyat: {s['fiyat']:.2f} TL | Günlük: %{s['degisim']:.2f}\n"
                f"Kapanışa yakın bölge: {s['giris_alt']:.2f}–{s['giris_ust']:.2f} TL\n"
                f"İzleme stopu: {s['stop']:.2f} TL\n"
                f"3% hedef: {s['hedef1']:.2f} TL | 5% hedef: {s['hedef2']:.2f} TL\n"
                f"Hacim (seans süresine göre): {s['hacim']:.2f}x | RSI: {s['rsi']:.1f}\n"
                f"20g direnç mesafesi: %{s['direnc']:.2f}\n"
                f"Para akışı göstergesi: {s['flow'].get('flow_score', 'veri yok')}\n\n"
            )

    mesaj += (
        "Filtre: 20g direnç yakınlığı, daralan fiyat aralığı, artan normalize hacim, "
        "yükselen SMA20 ve RSI. Bu sıralama tavan tahmini/garantisi değildir. "
        "Ertesi gün açılışta gap varsa fiyat kovalanmamalı; stop ve hedefler mekanik referanstır."
    )
    telegram(mesaj)
    print(mesaj)

if __name__ == "__main__":
    tara()

# Manual trigger refresh: 2026-12-07 evening scan request.

# Overnight momentum filter tightened: require at least 1.10x normalized volume; report one candidate only.
