import os
import re
import time
import requests
import yfinance as yf
import pandas as pd
import pykap
from flow_metrics import money_flow_metrics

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

def tara():
    hisseler = bist_hisselerini_al()
    print(f"Güncel BIST pay listesi: {len(hisseler)} kod")
    adaylar, veri_alinamayan = [], []
    veri_degerlendirilen = 0
    benchmark = None
    for index_symbol in ("XU100.IS", "^XU100"):
        try:
            endeks = yf.download(index_symbol, period="3mo", interval="1d", auto_adjust=True, progress=False)
            if isinstance(endeks.columns, pd.MultiIndex):
                endeks = endeks.xs(index_symbol, axis=1, level=0)
            if endeks is not None and not endeks.empty:
                benchmark = endeks
                print("BIST100 karşılaştırma verisi:", index_symbol)
                break
        except Exception as hata:
            print("Endeks sembolü alınamadı:", index_symbol, str(hata))
    if benchmark is None:
        print("BIST100 verisi yok; göreceli güç puanı nötr bırakılacak.")

    for baslangic in range(0, len(hisseler), 35):
        grup = hisseler[baslangic:baslangic + 35]
        try:
            paket = yf.download(tickers=[h + ".IS" for h in grup], period="3mo",
                                interval="1d", auto_adjust=True, progress=False,
                                group_by="ticker", threads=True)
        except Exception as hata:
            print("Veri paketi hatası:", str(hata))
            veri_alinamayan.extend(grup)
            time.sleep(2)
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

                if not {"Close", "High", "Volume"}.issubset(set(veri.columns)):
                    veri_alinamayan.append(hisse)
                    continue
                kapanis = veri["Close"].dropna()
                if len(kapanis) < 25:
                    veri_alinamayan.append(hisse)
                    continue
                hacim = veri["Volume"].reindex(kapanis.index).fillna(0)
                yuksek = veri["High"].reindex(kapanis.index)
                son, onceki = float(kapanis.iloc[-1]), float(kapanis.iloc[-2])
                if onceki <= 0 or pd.isna(son):
                    veri_alinamayan.append(hisse)
                    continue
                gunluk_degisim = (son / onceki - 1) * 100
                ort_hacim = float(hacim.iloc[-21:-1].mean())
                if ort_hacim <= 0:
                    veri_alinamayan.append(hisse)
                    continue
                hacim_orani = float(hacim.iloc[-1] / ort_hacim)
                ort20 = float(kapanis.rolling(20).mean().iloc[-1])
                rsi = float(rsi_hesapla(kapanis).iloc[-1])
                gun_yuksegi = float(yuksek.iloc[-1])
                if gun_yuksegi <= 0 or pd.isna(rsi):
                    veri_alinamayan.append(hisse)
                    continue
                veri_degerlendirilen += 1
                zirveye_uzaklik = (gun_yuksegi - son) / gun_yuksegi * 100
                flow = money_flow_metrics(veri, benchmark=benchmark, lookback=20)

                # Kapanış öncesi ertesi güne taşınabilecek momentumu ara.
                # Eski %6 üst sınırı, güçlü tavan adayı hisseleri (ör. sert ivmelenenler) baştan eliyordu.
                if gunluk_degisim < 0.5: continue
                if hacim_orani < 1.10: continue
                if son <= ort20: continue
                if not (50 <= rsi <= 85): continue
                if zirveye_uzaklik > 2.5: continue

                # Sert yükselişi cezalandırma; hacim, kapanışın gün içi zirveye yakınlığı
                # ve trendi birlikte puanla. Bu bir izleme sıralamasıdır, alım garantisi değildir.
                zirve_gucu = max(0.0, 2.5 - zirveye_uzaklik)
                teknik_puan = min(gunluk_degisim, 12) * 1.2 + min(hacim_orani, 5) * 3
                teknik_puan += max(0.0, rsi - 50) * 0.12 + zirve_gucu * 1.5
                puan = teknik_puan + flow["flow_score"] * 0.04
                adaylar.append({"hisse": hisse, "fiyat": son, "degisim": gunluk_degisim,
                                "hacim": hacim_orani, "rsi": rsi, "puan": puan, "flow": flow})
            except Exception as hata:
                print(hisse, "işleme hatası:", str(hata))
                veri_alinamayan.append(hisse)
        time.sleep(1)

    adaylar.sort(key=lambda x: x["puan"], reverse=True)
    secilenler = adaylar[:5]
    mesaj = ("BIST GENİŞ EVREN AKŞAM TARAMASI\n"
             f"Listelenen pay kodu: {len(hisseler)}\n"
             f"Verisi değerlendirilen: {veri_degerlendirilen}\n"
             f"Veri alınamayan/eksik: {len(set(veri_alinamayan))}\n\n")
    if not secilenler:
        mesaj += "Bugün belirlenen teknik kriterlere uyan aday bulunamadı.\n"
    else:
        mesaj += "Teknik kriterlere uyan en fazla 5 izleme adayı:\n\n"
        for sira, hisse in enumerate(secilenler, 1):
            mesaj += (f"{sira}) {hisse['hisse']}\n"
                      f"Fiyat: {hisse['fiyat']:.2f} TL\n"
                      f"Günlük değişim: %{hisse['degisim']:.2f}\n"
                      f"Hacim / ortalama: {hisse['hacim']:.2f} kat\n"
                      f"RSI: {hisse['rsi']:.1f}\n"
                      f"Tahmini alım baskısı puanı: {hisse['flow']['flow_score']:.1f}/100\n"
                      f"CMF: {hisse['flow']['cmf'] if hisse['flow']['cmf'] is not None else 'veri yok'} | "
                      f"MFI: {hisse['flow']['mfi'] if hisse['flow']['mfi'] is not None else 'veri yok'}\n"
                      f"OBV eğilimi: {'yukarı' if hisse['flow']['obv_up'] else ('aşağı' if hisse['flow']['obv_up'] is False else 'veri yok')}\n"
                      f"BIST100'e göre 5 günlük fark: {hisse['flow']['relative_strength'] if hisse['flow']['relative_strength'] is not None else 'veri yok'}\n\n")
    mesaj += "Puan; CMF/MFI/OBV ve BIST100 göreceli gücünden türetilen fiyat-hacim göstergesidir; gerçek alıcı-satıcı dağılımı veya net para girişi değildir. Bu çıktı alım emri değildir; gece gap riski vardır."
    telegram(mesaj)
    print(mesaj)

if __name__ == "__main__":
    tara()
