"""Projenin bütün ayarları tek yerde.

Neden tek dosya: tarih aralığı, şehirler veya klasör yolları değişince
kodun beş farklı yerini aramak yerine yalnızca burayı değiştiririz.
"""
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

# src/load_forecast/config.py -> iki üst klasör projenin köküdür.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # kaynaklardan geldiği gibi, dokunulmamış veri
PROCESSED_DIR = DATA_DIR / "processed"  # birleştirilmiş, modele hazır veri

# Türkiye 2016'dan beri yaz/kış saati uygulamıyor, sabit UTC+3.
# Başlangıcı 2021 seçtiğimiz için saat kayması (aynı saatin iki kez
# yaşanması ya da hiç yaşanmaması) diye bir sorunla uğraşmayacağız.
TZ_NAME = "Europe/Istanbul"
TZ = ZoneInfo(TZ_NAME)
START_DATE = date(2021, 1, 1)

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# EPİAŞ resmi tahmininin bozuk olduğu günler (keşif analizinde bulundu).
# 2025-04-07: tahmin bütün gün ~56.000 MWh'de sabit, gerçek tüketimle ilgisiz.
# Resmi tahminle kıyaslarken bu günler dışarıda bırakılır.
BAD_EPIAS_FORECAST_DAYS = ["2025-04-07"]

# Tüketimin büyük kısmı bu üç şehirde. Ülke geneli için tek bir sıcaklık
# yok; üç büyükşehrin sıcaklığı iyi bir vekil.
CITIES = {
    "istanbul": (41.01, 28.98),
    "ankara": (39.93, 32.86),
    "izmir": (38.42, 27.14),
}
