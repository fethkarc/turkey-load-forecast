# Türkiye Elektrik Tüketimi: Gün Öncesi Tahmin

Türkiye'nin saatlik elektrik tüketimini bir gün önceden tahmin eden model ve panel.
Sonuçlar EPİAŞ'ın resmi Yük Tahmin Planı ile karşılaştırılır.

> Proje geliştirme aşamasında (5. hafta: sinir ağı denemesi tamam). README proje
> ilerledikçe panel bağlantısıyla tamamlanacak.

## Şu ana kadarki sonuçlar

Test dönemi 01.01.2025 – bugün; tahmin her gün 10:00'da ertesi gün için, yalnızca o anda
bilinen verilerle (gerçekleşen sıcaklık değil, bir gün önceki hava tahmini) yapılıyor.
Model test dönemine dokunmadan, 2024'ün ikinci yarısıyla ayarlandı.

| Model | MAPE | Normal günler | Bayram/arife |
|---|---|---|---|
| Naif (geçen haftanın aynı saati) | %5,23 | %4,37 | %22,63 |
| Doğrusal: takvim + sıcaklık | %8,19 | %8,08 | %10,48 |
| Doğrusal: + gecikmeli tüketim | %3,68 | %3,43 | %8,60 |
| LightGBM (ham hedef) | %2,85 | %2,76 | %4,57 |
| LightGBM (oran hedefi) | %2,31 | %2,22 | %4,22 |
| MLP sinir ağı (3 tohum ortalaması) | %2,25 | %2,16 | %3,96 |
| **LightGBM + MLP ortalaması** | **%2,21** | **%2,13** | **%3,82** |
| EPİAŞ resmi tahmini | %2,76 | %2,66 | %4,81 |

LightGBM'e mutlak tüketim yerine "son 14 günün seviyesine oranı" tahmin ettirmek, artan
tüketim eğilimindeki ağaç modeli sorununu çözüyor ve hatayı %2,85'ten %2,31'e indiriyor.
Model 24 test ayının 19'unda EPİAŞ'ın yayımladığı tahminden düşük hatalı; ancak 2024 sonundan
beri hiç yeniden eğitilmediği için son aylarda EPİAŞ önde.

Aynı özelliklerle eğitilen küçük bir sinir ağı (PyTorch MLP) LightGBM'le başa baş; tek tek
tohumlar arasındaki fark (%2,24–2,34) iki model arasındaki farktan büyük. İki modelin ortalaması
en düşük hatayı veriyor.

Ayrıntılar: [`02_basit_modeller.ipynb`](notebooks/02_basit_modeller.ipynb),
[`03_lightgbm.ipynb`](notebooks/03_lightgbm.ipynb),
[`04_sinir_agi.ipynb`](notebooks/04_sinir_agi.ipynb)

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
pip install -r requirements.txt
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

## Testler

```bash
pytest
```

## Proje yapısı

```
src/load_forecast/   veri çekme ve (ilerleyen haftalarda) modeller
notebooks/           keşif analizi ve deneyler
tests/               pytest testleri
data/                indirilen veri (repoda yok, script ile üretilir)
```
