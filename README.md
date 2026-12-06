# BIST Geniş Evren Tarama

GitHub Actions, hafta içi Türkiye saatiyle 18:20'de KAP üzerinden güncel BIST pay kodlarını alır ve Yahoo Finance günlük verileriyle teknik tarama yapar.

- Sabit 54 sembollük liste yerine KAP'ın güncel pay kodu listesi kullanılır.
- Veriler 35 sembollük paketler halinde alınır.
- Günlük tarama kriterleri: günlük değişim, 20 günlük ortalama, hacim oranı, RSI ve gün içi zirveye uzaklık.
- En fazla 5 izleme adayı Telegram'a gönderilir.
- Bu çıktı otomatik alım emri veya kâr garantisi değildir.

Gerekli GitHub Actions secrets:
- TELEGRAM_BOT_TOKEN
- TELEGRAM_CHAT_ID

İş akışı GitHub'a yeni bir commit geldiğinde, elle başlatıldığında ve hafta içi zamanlanmış saatte çalışır.
