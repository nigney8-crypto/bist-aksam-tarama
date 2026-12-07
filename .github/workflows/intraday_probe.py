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


print("\nPAKET TESTI - tarayicinin kullandigi coklu sembol indirmesi")
paket_semboller = ["THYAO.IS", "ASELS.IS", "AKBNK.IS", "TUPRS.IS", "SISE.IS", "KCHOL.IS"]
paket = yf.download(tickers=paket_semboller, period="5d", interval="5m",
                    auto_adjust=True, group_by="ticker", threads=True,
                    progress=False, timeout=25)
print("PAKET BOS MU:", paket is None or paket.empty)
print("PAKET KOLON SEVIYELERI:", paket.columns.names if paket is not None and not paket.empty else None)
print("PAKET ILK KOLONLAR:", list(paket.columns[:12]) if paket is not None and not paket.empty else None)
if paket is not None and not paket.empty:
    for sembol in paket_semboller:
        try:
            eslesen = [seviye for seviye in (0,1) if sembol in paket.columns.get_level_values(seviye)]
            if not eslesen:
                print("PAKET FAIL", sembol, "sembol kolonlarda yok")
                continue
            parca = paket.xs(sembol, axis=1, level=eslesen[0]).dropna(subset=["Close"])
            print("PAKET OK", sembol, "mum", len(parca), "son", parca.index[-1] if len(parca) else None)
        except Exception as hata:
            print("PAKET FAIL", sembol, str(hata))
