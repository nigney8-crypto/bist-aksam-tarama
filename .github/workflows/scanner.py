import os
import requests
import yfinance as yf
import pandas as pd

# İlk tarama listesi: BIST 100 ağırlıklı hisseler
HISSELER = [
    "AEFES","AGHOL","AKBNK","AKSEN","ALARK","ARCLK","ASELS",
    "ASTOR","BIMAS","BRSAN","CCOLA","CIMSA","DOAS","DOHOL",
    "EGEEN","EKGYO","ENJSA","ENKAI","EREGL","FROTO","GARAN",
    "GUBRF","HALKB","ISCTR","ISDMR","KCHOL","KONTR","KOZAA",
    "KOZAL","KRDMD","MGROS","ODAS","OTKAR","OYAKC","PETKM",
    "PGSUS","SAHOL","SASA","SISE","SKBNK","SOKM","TAVHL",
    "TCELL","THYAO","TKFEN","TOASO","TSKB","TTKOM","TUPRS",
    "ULKER","VAKBN","VESBE","VESTL","YKBNK"
]

def telegram(mesaj):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if not token or not chat_id:
        raise RuntimeError("Telegram token veya chat ID eksik.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    try:
        yanit = requests.post(
            url,
            data={"chat_id": chat_id, "text": mesaj},
            timeout=20
        )
        yanit.raise_for_status()
        sonuc = yanit.json()

        if not sonuc.get("ok"):
            raise RuntimeError(
                sonuc.get("description", "Telegram mesajı kabul etmedi.")
            )

        print("Telegram mesajı başarıyla gönderildi.")

    except Exception as hata:
        print("TELEGRAM GÖNDERİM HATASI:", str(hata))
        raise  

def rsi_hesapla(kapanis):
    fark = kapanis.diff()
    kazanc = fark.clip(lower=0)
    kayip = -fark.clip(upper=0)

    ort_kazanc = kazanc.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    ort_kayip = kayip.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = ort_kazanc / ort_kayip.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))

def tara():
    adaylar = []

    for hisse in HISSELER:
        try:
            veri = yf.download(
                hisse + ".IS",
                period="3mo",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False
            )

            if veri.empty or len(veri) < 25:
                continue

            if isinstance(veri.columns, pd.MultiIndex):
                veri.columns = veri.columns.get_level_values(0)

            kapanis = veri["Close"].dropna()
            hacim = veri["Volume"].reindex(kapanis.index).fillna(0)
            yuksek = veri["High"].reindex(kapanis.index)

            son = kapanis.iloc[-1]
            onceki = kapanis.iloc[-2]

            gunluk_degisim = (son / onceki - 1) * 100
            ort_hacim = hacim.iloc[-21:-1].mean()

            if ort_hacim <= 0:
                continue

            hacim_orani = hacim.iloc[-1] / ort_hacim
            ort20 = kapanis.rolling(20).mean().iloc[-1]
            rsi = rsi_hesapla(kapanis).iloc[-1]
            gun_yuksegi = yuksek.iloc[-1]

            zirveye_uzaklik = (gun_yuksegi - son) / gun_yuksegi * 100

            # Ön eleme koşulları
            if not (0.8 <= gunluk_degisim <= 6):
                continue
            if hacim_orani < 1.2:
                continue
            if son <= ort20:
                continue
            if not (55 <= rsi <= 75):
                continue
            if zirveye_uzaklik > 1.5:
                continue

            puan = (
                gunluk_degisim
                + min(hacim_orani, 3) * 2
                + (rsi - 50) / 10
            )

            adaylar.append({
                "hisse": hisse,
                "fiyat": son,
                "degisim": gunluk_degisim,
                "hacim": hacim_orani,
                "rsi": rsi,
                "puan": puan
            })

        except Exception as hata:
            print(hisse, hata)

    adaylar.sort(key=lambda x: x["puan"], reverse=True)
    secilenler = adaylar[:3]

    if not secilenler:
        telegram(
            "BIST Akşam Taraması\n\n"
            "Bugün kriterlerimize uyan hisse bulunamadı."
        )
        return

    mesaj = "BIST AKŞAM TARAMASI\n"
    mesaj += "İzlemeye değer en fazla 3 aday:\n\n"

    for sira, hisse in enumerate(secilenler, 1):
        mesaj += (
            f"{sira}) {hisse['hisse']}\n"
            f"Fiyat: {hisse['fiyat']:.2f} TL\n"
            f"Günlük değişim: %{hisse['degisim']:.2f}\n"
            f"Hacim / ortalama: {hisse['hacim']:.2f} kat\n"
            f"RSI: {hisse['rsi']:.1f}\n\n"
        )

    mesaj += "Bu liste alım emri değildir. Ertesi gün ayrıca kontrol edilmeli."
    telegram(mesaj)

if __name__ == "__main__":
    tara()
