"""Tek komutla veri güncelleme:

    python -m load_forecast.update              # her şey
    python -m load_forecast.update --skip-epias # yalnızca hava durumu

Artımlı (incremental) çalışır: ilk çalıştırmada 2021'den bugüne her şeyi
indirir, sonrakilerde yalnızca son kayıttan bu yana gelenleri ekler. 7. haftada
GitHub Actions bu komutu her gün kendiliğinden çalıştıracak.

Çıktılar:
    data/raw/weather.parquet, consumption.parquet, epias_forecast.parquet
    data/processed/hourly.parquet  -> hepsinin saat saat birleşmiş hali

Neden parquet, CSV değil: sütun tiplerini ve saat dilimini korur, 5-10 kat
küçüktür ve çok daha hızlı okunur.
"""
import argparse
import os
from datetime import date, datetime, timedelta

import pandas as pd
from dotenv import load_dotenv

from .config import PROCESSED_DIR, RAW_DIR, ROOT, START_DATE, TZ
from .epias import EpiasClient
from .weather import fetch_temperature_forecasts, fetch_temperatures


def _load(name: str) -> pd.DataFrame | None:
    path = RAW_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _save(name: str, df: pd.DataFrame) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_DIR / f"{name}.parquet")


def _resume_from(existing: pd.DataFrame | None, lookback_days: int = 0) -> date:
    """Nereden devam edilecek: son kaydın günü, eksi lookback_days.

    Neden son günleri tekrar çekiyoruz: dünkü çalıştırma günün ortasında
    olduysa o gün yarım kalmıştır. Ayrıca Open-Meteo arşivi son birkaç günü
    önce model tahminiyle doldurur, ölçümler gelince düzeltir. Son günleri
    tekrar çekip üstüne yazmak ikisini de çözer.
    """
    if existing is None or existing.dropna(how="all").empty:
        return START_DATE
    last = existing.dropna(how="all").index.max().date()
    return max(START_DATE, last - timedelta(days=lookback_days))


def _merge(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    combined = new if existing is None else pd.concat([existing, new])
    # Aynı saat iki kez geldiyse yenisi kazanır.
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def update_weather(today: date) -> None:
    existing = _load("weather")
    # Arşiv "bugün"ü UTC'ye göre sayar; Türkiye'de gece 00:00–03:00 arası
    # bugünün tarihini reddeder. Dün dahil çekmek her saatte güvenli.
    end = today - timedelta(days=1)
    start = min(_resume_from(existing, lookback_days=7), end)
    print(f"Hava durumu: {start} -> {end}")
    _save("weather", _merge(existing, fetch_temperatures(start, end)))

    # Bir gün önce yapılmış sıcaklık tahminleri; yarını da kapsar.
    existing = _load("weather_forecast")
    start = _resume_from(existing, lookback_days=2)
    print(f"Hava tahmini: {start} -> {today + timedelta(days=1)}")
    _save("weather_forecast", _merge(existing, fetch_temperature_forecasts(start, today + timedelta(days=1))))


CONSUMPTION_SETTLE_HOURS = 3


def drop_unsettled(consumption: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Son saatlerin tüketimini atar.

    Neden (7. hafta, canlıda görüldü): EPİAŞ gerçek zamanlı tüketimin son
    saatlerini önce eksik yayımlayıp sonra düzeltiyor. Örneğin 21.12.2026
    13:00, 14:25'te 16,8 GW görünüyordu (gerçeği ~45 GW); bir önceki saat de
    ~%1 düşüktü. Bu saatler hem paneli hem modelin eğitimini bozar. Son 3 saati
    atıyoruz; sonraki güncelleme son 2 günü yeniden çektiği için kesinleşince
    eklenirler. Tahmini etkilemez: yarın için en yeni tüketim girdisi dünkü.
    """
    cutoff = pd.Timestamp(now).tz_convert(TZ).floor("h") - pd.Timedelta(hours=CONSUMPTION_SETTLE_HOURS)
    return consumption[consumption.index < cutoff]


def update_epias(today: date, now: datetime) -> None:
    client = EpiasClient()
    # Resmi tahmin bir gün önceden yayımlandığı için yarını da isteriz.
    ends = {"consumption": today, "epias_forecast": today + timedelta(days=1)}
    for series, end in ends.items():
        existing = _load(series)
        start = _resume_from(existing, lookback_days=2)
        print(f"EPİAŞ {series}: {start} -> {end}")
        new = client.fetch(series, start, end).to_frame()
        merged = _merge(existing, new)
        if series == "consumption":
            merged = drop_unsettled(merged, now)
        _save(series, merged)


def build_processed() -> pd.DataFrame:
    """Ham dosyaları saat saat tek tabloda birleştirir."""
    frames = [df for name in ("consumption", "epias_forecast", "weather", "weather_forecast")
              if (df := _load(name)) is not None]
    if not frames:
        raise RuntimeError("Hiç ham veri yok; önce güncellemeyi çalıştırın.")
    hourly = pd.concat(frames, axis=1).sort_index()
    hourly.index.name = "time"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(PROCESSED_DIR / "hourly.parquet")
    return hourly


def main() -> None:
    parser = argparse.ArgumentParser(description="Veriyi güncelle")
    parser.add_argument("--skip-epias", action="store_true", help="EPİAŞ'ı atla (hesap yoksa)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    now = datetime.now(TZ)
    today = now.date()

    update_weather(today)
    if not args.skip_epias:
        update_epias(today, now)

    hourly = build_processed()
    print(f"\nHazır: data/processed/hourly.parquet  ({len(hourly):,} saat, "
          f"{hourly.index.min():%Y-%m-%d} -> {hourly.index.max():%Y-%m-%d %H:%M})")
    print("Boş değer sayıları:")
    print(hourly.isna().sum().to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Neden: GitHub'da kayıtları görmek giriş ister; bu satır sebebi
        # çalışmanın özet sayfasına da yazar.
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::error::{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}")
        raise
