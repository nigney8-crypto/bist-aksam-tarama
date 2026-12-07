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

def sembol_cercevesi(paket, sembol, grup_boyutu):
    """yfinance'in farklı MultiIndex kolon sıralamalarını güvenli biçimde çözer."""
    if paket is None or paket.empty:
        return None
    if isinstance(paket.columns, pd.MultiIndex):
        for seviye in range(paket.columns.nlevels):
            degerler = [str(x).strip().upper() for x in paket.columns.get_level_values(seviye)]
            if sembol.upper() in degerler:
                try:
                    veri = paket.xs(sembol.upper(), axis=1, level=seviye, drop_level=True).copy()
                    if isinstance(veri.columns, pd.MultiIndex):
                        veri.columns = veri.columns.get_level_values(-1)
                    veri.columns = [str(x).strip().title() for x in veri.columns]
                    return veri
                except Exception as hata:
                    print("Kolon ayırma hatası", sembol, str(hata))
        return None
    if grup_boyutu == 1:
        veri = paket.copy()
        veri.columns = [str(x).strip().title() for x in veri.columns]
        return veri
    return None


def tekil_hisse_verisi_al(hisse):
    """Eksik kalan sembolü tekil olarak iki kez yeniden dener."""
    son_hata = None
    for deneme in range(2):
        try:
            veri = yf.download(hisse + ".IS", period="3mo", interval="1d",
                               auto_adjust=True, progress=False, threads=False,
                               timeout=20)
            if veri is not None and not veri.empty:
                return sembol_cercevesi(veri, hisse + ".IS", 1)
            son_hata = "Yahoo boş veri döndürdü"
        except Exception as hata:
            son_hata = str(hata)
        time.sleep(1)
    print("Tekil veri alınamadı", hisse, son_hata)
    return None


def aday_puani(degisim, hacim_orani, rsi, direnc_mesafe, sikisma, flow_score,
               kapanis_konumu, fiyat, sma20, sma20_once):
    """Teknik sıralama puanı; olasılık veya getiri tahmini değildir."""
    if 0.3 <= degisim <= 3.5:
        momentum = 18.0
    elif -0.5 <= degisim < 0.3:
        momentum = 10.0 + max(0.0, degisim + 0.5) * 8.0
    elif 3.5 < degisim <= 5.5:
        momentum = max(4.0, 18.0 - (degisim - 3.5) * 7.0)
    else:
        momentum = max(0.0, 5.0 - abs(degisim - 5.5) * 1.5)
    hacim_puani = min(max(hacim_orani, 0.0) / 1.6, 1.0) * 18.0
    rsi_puani = max(0.0, 14.0 - abs(rsi - 58.0) * 0.5)
    kapanis_puani = max(0.0, min(1.0, kapanis_konumu)) * 14.0
    direnc_puani = max(0.0, 14.0 - max(0.0, abs(direnc_mesafe) - 0.5) * 2.3)
    trend_puani = 10.0 if fiyat > sma20 and sma20 > sma20_once else (5.0 if fiyat > sma20 else 0.0)
    akis_puani = max(0.0, min(float(flow_score), 100.0)) * 0.08
    sikisma_puani = max(0.0, 4.0 - max(0.0, sikisma - 0.08) * 20.0)
    return round(momentum + hacim_puani + rsi_puani + kapanis_puani +
                 direnc_puani + trend_puani + akis_puani + sikisma_puani, 1)

def tara():
    simdi = datetime.now(IST)
    bugun = simdi.date()
    hisseler = bist_hisselerini_al()
    print(f"Güncel BIST pay listesi: {len(hisseler)} kod")

    adaylar, veri_alinamayan = [], []
    veri_sorunlari = {}
    veri_ornekleri = {}
    def sorun_kaydet(sembol, neden):
        veri_alinamayan.append(sembol)
        veri_sorunlari[neden] = veri_sorunlari.get(neden, 0) + 1
        veri_ornekleri.setdefault(neden, [])
        if len(veri_ornekleri[neden]) < 8:
            veri_ornekleri[neden].append(sembol)
    veri_degerlendirilen = 0
    benchmark = None
    benchmark_sembol = None

    for index_symbol in ("XU100.IS", "^XU100"):
        try:
            endeks = yf.download(index_symbol, period="3mo", interval="1d",
                                 auto_adjust=True, progress=False, threads=False, timeout=20)
            if isinstance(endeks.columns, pd.MultiIndex):
                endeks = sembol_cercevesi(endeks, index_symbol, 1)
            if endeks is not None and not endeks.empty and "Close" in endeks.columns:
                benchmark = endeks
                benchmark_sembol = index_symbol
                break
        except Exception as hata:
            print("Endeks verisi alınamadı:", index_symbol, str(hata))
    if benchmark is None:
        print("UYARI: BIST100 endeks verisi yok; gece taşıma filtresi sıkılaştırılacak.")
    else:
        print("BIST100 karşılaştırma verisi:", benchmark_sembol)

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
            for sembol in grup:
                sorun_kaydet(sembol, "toplu_istek_hatasi")
            time.sleep(1)
            continue

        if paket is None or paket.empty:
            for sembol in grup:
                sorun_kaydet(sembol, "toplu_istek_bos")
            time.sleep(1)
            continue

        for hisse in grup:
            sembol = hisse + ".IS"
            try:
                veri = sembol_cercevesi(paket, sembol, len(grup))
                gerekli = {"Open", "High", "Low", "Close", "Volume"}
                if veri is None or not gerekli.issubset(set(veri.columns)):
                    # Paket yanıtında kaybolan sembolü tekil istekle tekrar dene.
                    veri = tekil_hisse_verisi_al(hisse)
                if veri is None or not gerekli.issubset(set(veri.columns)):
                    sorun_kaydet(hisse, "veri_yok_veya_kolon_eksik")
                    continue

                veri = veri.dropna(subset=["Close", "High", "Low", "Volume"])
                if len(veri) < 30:
                    sorun_kaydet(hisse, "gecmis_veri_30_gunden_az")
                    continue

                # Kapanış öncesi güncel seans verisi yoksa eski veriyi aday gibi göstermiyoruz.
                son_tarih = pd.Timestamp(veri.index[-1]).date()
                if son_tarih != bugun:
                    sorun_kaydet(hisse, "son_veri_guncel_tarih_degil")
                    continue

                kapanis = veri["Close"].astype(float)
                yuksek = veri["High"].astype(float)
                dusuk = veri["Low"].astype(float)
                hacim = veri["Volume"].astype(float)

                fiyat = float(kapanis.iloc[-1])
                onceki = float(kapanis.iloc[-2])
                if fiyat <= 0 or onceki <= 0:
                    sorun_kaydet(hisse, "gecersiz_fiyat")
                    continue

                degisim = (fiyat / onceki - 1.0) * 100.0
                ort_hacim = float(hacim.iloc[-21:-1].mean())
                if ort_hacim <= 0:
                    sorun_kaydet(hisse, "ortalama_hacim_yok")
                    continue

                # Gün içi kısmi hacmi, seansın geçen süresine göre normalize et.
                hacim_orani = float(hacim.iloc[-1] / ort_hacim / seans_orani)
                sma20 = float(kapanis.rolling(20).mean().iloc[-1])
                sma20_once = float(kapanis.rolling(20).mean().iloc[-6])
                rsi = float(rsi_hesapla(kapanis).iloc[-1])
                onceki_direnc = float(yuksek.iloc[-21:-1].max())
                if onceki_direnc <= 0 or pd.isna(rsi) or pd.isna(sma20):
                    sorun_kaydet(hisse, "teknik_gosterge_hesaplanamadi")
                    continue

                direnc_mesafe = (fiyat / onceki_direnc - 1.0) * 100.0
                gun_ici_zirve_uzaklik = (float(yuksek.iloc[-1]) - fiyat) / fiyat * 100.0
                son20_yuksek = float(yuksek.iloc[-20:].max())
                son20_dusuk = float(dusuk.iloc[-20:].min())
                sikisma = (son20_yuksek - son20_dusuk) / fiyat

                veri_degerlendirilen += 1

                # Sert eleme yalnızca bariz zayıf/aşırı riskli profilleri dışarıda bırakır.
                # Diğer teknik özellikler puanlanır; hepsinin aynı anda tutması gerekmez.
                kapanis_konumu = ((fiyat - float(dusuk.iloc[-1])) /
                                  max(0.000001, float(yuksek.iloc[-1]) - float(dusuk.iloc[-1])))
                if degisim < -2.0 or degisim > 7.5:
                    continue
                if hacim_orani < 0.65 or rsi < 38 or rsi > 82:
                    continue
                if fiyat < sma20 * 0.97 or kapanis_konumu < 0.45:
                    continue

                flow = money_flow_metrics(veri, benchmark=benchmark, lookback=20)
                puan = aday_puani(degisim, hacim_orani, rsi, direnc_mesafe,
                                  sikisma, flow.get("flow_score", 50),
                                  kapanis_konumu, fiyat, sma20, sma20_once)
                if puan < 45:
                    continue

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
                sorun_kaydet(hisse, "isleme_hatasi")

        time.sleep(1)

    adaylar.sort(key=lambda x: x["puan"], reverse=True)
    secilenler = adaylar[:3]
    kapsam_yuzdesi = (veri_degerlendirilen / len(hisseler) * 100.0) if hisseler else 0.0

    mesaj = (
        "BIST KAPANIŞ ÖNCESİ / ERTESİ GÜN ADAY TARAMASI\n"
        f"Tarih: {bugun.strftime('%d.%m.%Y')} | Saat: {simdi.strftime('%H:%M')}\n"
        f"Pay listesi: {len(hisseler)} | Güncel verisi değerlendirilen: {veri_degerlendirilen}\n"
        f"Verisi eksik/eski: {len(set(veri_alinamayan))}\n"
        f"Değerlendirilebilir veri kapsamı: %{kapsam_yuzdesi:.1f}\n"
        f"BIST100 filtresi: {benchmark_sembol if benchmark is not None else 'VERİ YOK — sıkı filtre uygulandı'}\n\n"
    )
    if veri_sorunlari:
        mesaj += "VERİ SORUNU DAĞILIMI:\n"
        for neden, adet in sorted(veri_sorunlari.items(), key=lambda x: x[1], reverse=True):
            ornek = ", ".join(veri_ornekleri.get(neden, []))
            mesaj += f"- {neden}: {adet} | Örnek: {ornek}\n"
        mesaj += "\n"

    if not secilenler:
        mesaj += (
            f"Değerlendirilebilen {veri_degerlendirilen} pay içinde erken kırılım kriterlerine uyan güvenilir aday çıkmadı. "
            f"{len(set(veri_alinamayan))} sembolde veri eksik/eski olduğu için sonuç tam evreni temsil etmeyebilir. "
            "Sırf listeyi doldurmak için zayıf aday eklenmedi.\n"
        )
    else:
        mesaj += "ÖNE ÇIKAN EN FAZLA 3 KAPANIŞ ÖNCESİ / ERTESİ SABAH ADAYI (puan olasılık değildir):\n\n"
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
        "Yeni yöntem: momentum, normalize hacim, RSI, kapanış gücü, direnç yakınlığı, trend ve fiyat-hacim akışı puanlanır; tüm koşulların aynı anda oluşması beklenmez. "
        "Bu sıralama tavan tahmini/garantisi değildir. "
        "Ertesi gün açılışta gap varsa fiyat kovalanmamalı; stop ve hedefler mekanik referanstır."
    )
    telegram(mesaj)
    print(mesaj)

if __name__ == "__main__":
    tara()

# Manual trigger refresh: 2026-12-07 evening scan request.

# Scored ranking: relaxed intersection filter; report up to three candidates.
