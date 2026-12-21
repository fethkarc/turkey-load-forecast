# Türkiye Elektrik Tüketimi: Gün Öncesi Tahmin

[![Testler](https://github.com/fethkarc/turkey-load-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/fethkarc/turkey-load-forecast/actions/workflows/tests.yml)
[![Günlük tahmin](https://github.com/fethkarc/turkey-load-forecast/actions/workflows/daily.yml/badge.svg)](https://github.com/fethkarc/turkey-load-forecast/actions/workflows/daily.yml)
[![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-blue.svg)](LICENSE)

Türkiye'nin saatlik elektrik tüketimini bir gün önceden tahmin eden model ve her gün kendini
güncelleyen panel. Sonuçlar EPİAŞ'ın yayımladığı resmi Yük Tahmin Planı ile karşılaştırılır.

**Canlı panel: https://turkey-load-forecast-fmutullgzhozar2kp2f3v7.streamlit.app/**

**Sonuç:** İki yıllık testte (2025–2026) LightGBM modelinin hatası **%2,03 MAPE**; EPİAŞ'ın resmi
tahmininde **%2,76**. Hata %26 daha düşük ve fark istatistiksel olarak anlamlı.

![Çeyreklere göre hata](reports/figures/26_son_model_ceyrek.png)

> **In English:** Day-ahead hourly electricity load forecasting for Türkiye. A LightGBM model,
> retrained monthly and evaluated on 2025–2026 with strict issue-time rules (forecast made at
> 10:00 for the next day, using only data available then, including archived weather *forecasts*),
> reaches 2.03% MAPE vs. 2.76% for the official forecast published by EPİAŞ, the Turkish market
> operator (95% block-bootstrap CI of the daily difference: −0.93 to −0.53 pp). A Streamlit panel
> and a GitHub Actions job publish a new forecast every morning.

## Problem

Elektrik depolanamadığı için üretim her an tüketime eşit olmalı. Santrallerin ertesi gün ne kadar
üreteceği, gün öncesi piyasasında bir gün önceden belirleniyor; bu yüzden ertesi günün saatlik
tüketimini iyi tahmin etmek hem şebeke güvenliği hem maliyet için önemli. EPİAŞ bu tahmini her gün
yayımlıyor; bu proje, açık veriyle ve açık kodla aynı işi yapıp ne kadar yaklaşılabildiğini ölçüyor.

## Yaklaşım

**Veri (2021'den bugüne).** EPİAŞ Şeffaflık Platformu'ndan saatlik gerçek zamanlı tüketim ve resmi
yük tahmin planı; Open-Meteo'dan İstanbul, Ankara ve İzmir için gerçekleşen sıcaklık ve
**bir gün önce yapılmış sıcaklık tahmini**.

**Tahmin anı kuralı.** Tahmin her gün 10:00'da ertesi günün 24 saati için yapılıyor. Model yalnızca o
anda bilinenleri kullanabilir:

- dünün tüketimi henüz tam değil → en yeni tüketim girdisi 2 gün önceki (`lag_48`), ayrıca 7 ve 14 gün önceki;
- yarının gerçekleşen sıcaklığı yok → yarın için yapılmış hava *tahmini*;
- takvim: hafta günü, saat, resmi ve dini bayramlar, arifeler, köprü günleri, bayrama uzaklık.

Bu kural bir testle korunuyor: tahmin anından sonraki tüketim silindiğinde ertesi günün özellikleri
birebir aynı kalmalı (`tests/test_features.py::test_no_leakage`).

**Model.** LightGBM. İki önemli tercih:

- **Oran hedefi:** Mutlak tüketim yerine "son 14 günün (bayram dışı) seviyesine oranı" tahmin ediliyor.
  Ağaç modelleri eğitimde gördüklerinden yüksek değer üretemediği için artan tüketimde geride kalıyordu.
- **Sıcaklık değişimi:** Geçen haftaya göre sıcaklığın, ısıtma ve soğutma derecesinin değişimi.
  Model geçen haftanın tüketimini biliyor ama o günkü havayı bilmiyordu.

**Değerlendirme.** Eğitim 2024 sonuna kadar, ayarlar 2024'ün ikinci yarısıyla seçildi; test 2025 başından
bugüne. Testte modeller her ay o ana kadarki veriyle yeniden eğitildi (genişleyen pencere). EPİAŞ ile
yalnızca ikisinin de tahmini olan saatler karşılaştırılıyor.

## Sonuçlar

Test dönemi 01.01.2025 – 20.12.2026 (17.207 saat):

| Model | MAPE | Normal günler | Bayram/arife |
|---|---|---|---|
| Naif (geçen haftanın aynı saati) | %5,23 | %4,37 | %22,63 |
| Doğrusal: takvim + sıcaklık + gecikmeli tüketim | %3,49 | %3,23 | %8,68 |
| MLP sinir ağı (PyTorch, 3 tohum ortalaması) | %2,19 | %2,09 | %4,19 |
| **LightGBM** (oran hedefi + sıcaklık değişimi) | **%2,03** | **%1,91** | **%4,45** |
| LightGBM + MLP ortalaması | %1,98 | %1,89 | %3,93 |
| EPİAŞ resmi tahmini | %2,76 | %2,66 | %4,81 |

- **EPİAŞ'a göre:** Günlük hata farkının %95 güven aralığı (haftalık blok bootstrap) −0,93 ile −0,53
  puan; 24 ayın 22'sinde ve günlerin %69'unda EPİAŞ'tan iyi. En büyük fark sabah tırmanışında, öğle
  saatlerinde ve pazar günleri.
- **Panelde LightGBM kullanılıyor:** MLP ile ortalaması yalnızca 0,05 puan kazandırıyor ama PyTorch
  bağımlılığı ve uzun eğitim getiriyor.

**Yolda öğrenilenler:**

- **Oran hedefi** ağaç modelinin hatasını %2,85'ten %2,31'e indirdi (tek seferlik eğitim).
- **Aylık yeniden eğitim** bütün modellerde hatayı düşürdü (LightGBM %2,31 → %2,23).
- **Sıcaklık değişimi** hatayı %2,23'ten %2,03'e indirdi; kazanç en çok yaz sıcak dalgalarında.
- **Kış tüketiminin soğuğa duyarlılığı 2023–2024 kışından beri yaklaşık iki katına çıktı** (1 °C
  soğuma başına ~%0,5'ten ~%1'e). Ani soğuk dalgalarında (ör. Aralık 2026) EPİAŞ hâlâ belirgin biçimde
  daha iyi; 2026'nın son çeyreğinde EPİAŞ önde (%1,85'e karşı %2,07). Dini bayramlar ve yılbaşı da en
  zor günler.
- **Denenip işe yaramayan:** yeni verilere daha fazla ağırlık vermek (%2,23 → %2,26).
- **Canlıda bulunan:** EPİAŞ son saatlerin tüketimini önce eksik yayımlayıp sonra düzeltiyor; bu
  saatler kesinleşene kadar veriye alınmıyor.

**Çekinceler:**

- Sıcaklık değişimi fikri test dönemindeki hata analizinden çıktı (ayarı doğrulama döneminde seçilse
  de); test sonucu biraz iyimser olabilir. Asıl sınav paneldeki canlı tahminler.
- Hava tahmini için ~24 saat önceki tahmin kullanılıyor; gerçekte yarının son saatleri 37 saat ileride.
- EPİAŞ planının tam yayın saati ve hedeflediği tüketim tanımı doğrulanmadı.

## Analizler

| Notebook | İçerik |
|---|---|
| [`01_kesif_analizi`](notebooks/01_kesif_analizi.ipynb) | Mevsimsellik, sıcaklık–tüketim ilişkisi (asimetrik U), bayramlar, veri kalitesi |
| [`02_basit_modeller`](notebooks/02_basit_modeller.ipynb) | Naif ve doğrusal çıtalar, sızıntı kuralı |
| [`03_lightgbm`](notebooks/03_lightgbm.ipynb) | Özellikler, oran hedefi, ayar seçimi, özellik önemleri |
| [`04_sinir_agi`](notebooks/04_sinir_agi.ipynb) | PyTorch MLP, tohum değişkenliği, ortalama |
| [`05_degerlendirme`](notebooks/05_degerlendirme.ipynb) | Kayan pencere testi, hata analizi, güven aralıkları, EPİAŞ karşılaştırması |

![Sıcaklık ve tüketim](reports/figures/05_sicaklik_u.png)

## Nasıl çalıştırılır

```bash
git clone https://github.com/fethkarc/turkey-load-forecast.git
cd turkey-load-forecast
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt   # yalnızca panel ve günlük tahmin için: requirements.txt
pip install -e .
```

EPİAŞ verisi için ücretsiz bir [Şeffaflık Platformu](https://seffaflik.epias.com.tr) hesabı gerekir.
`.env.example` dosyasını `.env` olarak kopyalayıp kullanıcı adı ve şifreyi yazın.

```bash
python -m load_forecast.update     # veriyi indir (ilk sefer 2021'den bugüne, sonra yalnızca yeniler)
python -m load_forecast.forecast   # modeli eğit, yarının 24 saatini tahmin et
streamlit run streamlit_app.py     # paneli aç
python -m load_forecast.backtest   # 2025'ten bugüne aylık yeniden eğitimle test (~45 dk)
pytest                             # testler
```

## Otomasyon

- [`daily.yml`](.github/workflows/daily.yml): Her gün 10:00 ve 18:00'de (Türkiye saati) veriyi
  günceller, yarını tahmin eder ve sonucu repodaki `data` dalına yazar; panel oradan okur. Her gün için
  yapılan **ilk tahmin saklanır ve sonradan değiştirilmez**; `issued_at` tahminin yapıldığı anı kaydeder.
- [`tests.yml`](.github/workflows/tests.yml): Her gönderimde testleri çalıştırır (sızıntı testi,
  özellikler, modeller, günlük tahmin, veri işleme).

## Proje yapısı

```
src/load_forecast/
  epias.py, weather.py, update.py   veri çekme ve güncelleme
  holidays_tr.py, features.py       takvim ve özellikler
  baselines.py, gbm.py, nn.py       modeller
  evaluate.py, backtest.py          değerlendirme ve geriye dönük test
  forecast.py                       günlük tahmin
streamlit_app.py                    panel
notebooks/                          analizler
reports/figures/                    grafikler
tests/                              pytest testleri
data/                               indirilen veri (repoda yok; GitHub'da `data` dalında)
```

## Lisans

[MIT](LICENSE). Veri kaynaklarının kendi kullanım koşulları geçerlidir:
[EPİAŞ Şeffaflık Platformu](https://seffaflik.epias.com.tr), [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
