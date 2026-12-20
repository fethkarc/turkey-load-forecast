# Türkiye Elektrik Tüketimi: Gün Öncesi Tahmin

Türkiye'nin saatlik elektrik tüketimini bir gün önceden tahmin eden model ve panel.
Sonuçlar EPİAŞ'ın resmi Yük Tahmin Planı ile karşılaştırılır.

> Proje geliştirme aşamasında (2. hafta: keşif analizi tamam). README proje
> ilerledikçe model sonuçları ve panel bağlantısıyla tamamlanacak.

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
