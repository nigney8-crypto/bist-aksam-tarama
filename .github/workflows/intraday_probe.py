import yfinance as yf

SEMBOLLER = ["THYAO.IS", "ASELS.IS", "AKBNK.IS", "TUPRS.IS", "SISE.IS", "KCHOL.IS"]

print("BIST 5 dakikalik veri erisim testi - 7 Aralik canli dogrulama")
print("yfinance surumu:", yf.__version__)
basarili = 0
for sembol in SEMBOLLER:
    try:
        veri = yf.download(
            tickers=sembol,
            period="5d",
            interval="5m",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if veri is None or veri.empty:
            print(f"FAIL {sembol}: 5 dakikalik veri yok")
            continue
        print(f"KOLONLAR {sembol}: {list(veri.columns)}")
        son_zaman = veri.index[-1]
        son = veri.iloc[-1]
        kapanis = float(son["Close"].iloc[0] if hasattr(son["Close"], "iloc") else son["Close"])
        hacim = float(son["Volume"].iloc[0] if hasattr(son["Volume"], "iloc") else son["Volume"])
        print(f"OK {sembol}: mum={len(veri)}, son_zaman={son_zaman}, kapanis={kapanis:.2f}, hacim={hacim:.0f}")
        basarili += 1
    except Exception as hata:
        print(f"FAIL {sembol}: {hata}")

print(f"SONUC: {basarili}/{len(SEMBOLLER)} sembolde 5 dakikalik veri alindi")
if basarili < 4:
    raise SystemExit("5 dakikalik veri kapsami yetersiz; canli sinyal sistemi etkinlestirilmedi.")
