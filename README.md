# Türkiye Elektrik Tüketimi: Gün Öncesi Tahmin

Türkiye'nin saatlik elektrik tüketimini bir gün önceden tahmin eden model ve panel.
Sonuçlar EPİAŞ'ın resmi Yük Tahmin Planı ile karşılaştırılır.

**Canlı panel: https://turkey-load-forecast-fmutullgzhozar2kp2f3v7.streamlit.app/**
Her sabah 10:00'da ertesi günün tahmini ve EPİAŞ planıyla karşılaştırma; kendiliğinden güncellenir.

## Sonuçlar

Test dönemi 01.01.2025 – 20.12.2026 (17.207 saat). Tahmin her gün 10:00'da ertesi gün için,
yalnızca o anda bilinen verilerle (gerçekleşen sıcaklık değil, bir gün önceki hava tahmini)
yapılıyor. Modeller her ay, o ana kadarki bütün veriyle yeniden eğitiliyor (genişleyen pencere);
ayarlar test dönemine dokunmadan, 2024'ün ikinci yarısıyla seçildi.

| Model | MAPE | Normal günler | Bayram/arife |
|---|---|---|---|
| Naif (geçen haftanın aynı saati) | %5,23 | %4,37 | %22,63 |
| Doğrusal: takvim + sıcaklık + gecikmeli tüketim | %3,49 | %3,23 | %8,68 |
| MLP sinir ağı (PyTorch, 3 tohum ortalaması) | %2,19 | %2,09 | %4,19 |
| **LightGBM** (oran hedefi + sıcaklık değişimi) | **%2,03** | **%1,91** | **%4,45** |
| LightGBM + MLP ortalaması | %1,98 | %1,89 | %3,93 |
| EPİAŞ resmi tahmini | %2,76 | %2,66 | %4,81 |

**LightGBM, EPİAŞ'ın yayımladığı tahminden %26 daha düşük hatalı.** Günlük hata farkının %95
güven aralığı (haftalık blok bootstrap) −0,93 ile −0,53 puan arasında; 24 ayın 22'sinde ve
günlerin %69'unda EPİAŞ'tan iyi. Panelde LightGBM kullanılıyor: MLP ile ortalama yalnızca
0,05 puan kazandırıyor ama PyTorch bağımlılığı ve uzun eğitim getiriyor.

Yolda öğrenilenler:

- **Oran hedefi:** Mutlak tüketim yerine "son 14 günün seviyesine oranı" tahmin etmek, ağaç
  modelinin artan tüketim eğilimini izleyememe sorununu çözdü (%2,85 → %2,31, tek seferlik eğitim).
- **Aylık yeniden eğitim:** Bütün modellerde hatayı düşürdü (LightGBM %2,31 → %2,23).
- **Sıcaklık değişimi:** Hata analizinde model, hava değiştiğinde geçen haftanın tüketimine fazla
  yaslanıyordu. Geçen haftaya göre sıcaklık değişimini eklemek hatayı %2,23'ten %2,03'e indirdi;
  kazanç en çok yaz sıcak dalgalarında.
- **Kış tüketiminin soğuğa duyarlılığı** 2023–2024 kışından beri yaklaşık iki katına çıktı (1 °C
  soğuma başına ~%0,5'ten ~%1'e). Ani soğuk dalgalarında (ör. Aralık 2026) EPİAŞ hâlâ belirgin
  biçimde daha iyi; 2026'nın son çeyreğinde EPİAŞ önde (%1,85'e karşı %2,07); dini bayramlar ve yılbaşı da en zor günler.
- **Denenip işe yaramayan:** yeni verilere daha fazla ağırlık vermek (%2,23 → %2,26).

Not: Sıcaklık değişimi fikri test dönemindeki hata analizinden çıktı (ayarı doğrulama döneminde
seçilse de), bu yüzden test sonucu biraz iyimser olabilir. EPİAŞ tahmininin yayın saati ve
hedeflediği tüketim tanımı doğrulanmadı.

Ayrıntılar: [`02_basit_modeller.ipynb`](notebooks/02_basit_modeller.ipynb),
[`03_lightgbm.ipynb`](notebooks/03_lightgbm.ipynb),
[`04_sinir_agi.ipynb`](notebooks/04_sinir_agi.ipynb),
[`05_degerlendirme.ipynb`](notebooks/05_degerlendirme.ipynb)

![Çeyreklere göre hata](reports/figures/26_son_model_ceyrek.png)

## Keşif analizinden öne çıkanlar

Ayrıntılar: [`notebooks/01_kesif_analizi.ipynb`](notebooks/01_kesif_analizi.ipynb)

![Sıcaklık ve tüketim](reports/figures/05_sicaklik_u.png)

- **Asimetrik U:** Tüketim 14–20 °C'de en düşük. Sıcakta dik artıyor (klima elektrikle),
  soğukta yavaş (ısınma ağırlıklı doğalgazla).
- **Bayramlar:** Dini bayramlarda tüketim ~%29 düşüyor; "geçen haftanın aynı saati"
  tahmini bayramlarda %22,7 hata yapıyor.
- **Çıta:** Naif tahmin ~%5 MAPE, EPİAŞ'ın resmi tahmini ~%2,9 MAPE.
- **Veri kalitesi:** EPİAŞ resmi tahmininde bir boş, bir bozuk gün bulundu ve karşılaştırmadan çıkarıldı.

## Veri

| Kaynak | İçerik |
|---|---|
| [EPİAŞ Şeffaflık Platformu](https://seffaflik.epias.com.tr) | Saatlik gerçek zamanlı tüketim ve resmi yük tahmini |
| [Open-Meteo](https://open-meteo.com) | İstanbul, Ankara, İzmir saatlik sıcaklık |

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt   # yalnızca panel/tahmin için: requirements.txt
pip install -e .
```

EPİAŞ verisi için ücretsiz bir Şeffaflık Platformu hesabı gerekir.
`.env.example` dosyasını `.env` olarak kopyalayıp kullanıcı adı ve şifreyi yazın.

## Veriyi güncelleme

```bash
python -m load_forecast.update               # tüm veri
python -m load_forecast.update --skip-epias  # yalnızca hava durumu
```

İlk çalıştırma 2021'den bugüne her şeyi indirir; sonrakiler yalnızca yeni saatleri ekler.
Sonuç: `data/processed/hourly.parquet`.

## Geriye dönük test

```bash
python -m load_forecast.backtest   # her ay yeniden eğitim, ~45 dk -> data/processed/backtest.parquet
```

`05_degerlendirme.ipynb` bu dosyayı okur.

## Günlük tahmin ve panel

```bash
python -m load_forecast.update     # veriyi güncelle
python -m load_forecast.forecast   # modeli eğit, yarının 24 saatini tahmin et -> data/live/forecasts.parquet
streamlit run streamlit_app.py     # paneli aç
```

GitHub Actions ([`daily.yml`](.github/workflows/daily.yml)) her gün 10:00 ve 18:00'de (Türkiye saati)
ilk iki komutu çalıştırır ve sonucu repodaki `data` dalına yazar; panel oradan okur. Her gün
için yapılan **ilk tahmin saklanır ve sonradan değiştirilmez**, `issued_at` sütunu tahminin
yapıldığı anı kaydeder.

## Testler

```bash
pytest
```

## Proje yapısı

```
src/load_forecast/   veri çekme, özellikler, modeller, geriye dönük test
notebooks/           keşif analizi ve deneyler
tests/               pytest testleri
data/                indirilen veri (repoda yok, script ile üretilir)
```
