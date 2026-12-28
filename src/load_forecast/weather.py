"""Open-Meteo'dan saatlik geçmiş sıcaklık çeker (kayıt ve anahtar gerekmez).

Neden sıcaklık: tüketimi en çok etkileyen dış etken. Kışın ısıtma, yazın
klima yükü artırır; sıcaklık-tüketim grafiği bu yüzden "U" şeklindedir.

Not (sızıntı uyarısı): Buradaki veri *gerçekleşen* sıcaklıktır. Yarını tahmin
ederken gerçekte elimizde yarının ölçülmüş sıcaklığı değil, hava *tahmini*
olur. 4. haftada Open-Meteo'nun geçmiş tahmin arşivini ekleyip modeli o veriyle
eğiteceğiz; keşif analizi için gerçekleşen sıcaklık yeterli.
"""
from datetime import date

import pandas as pd
import requests

from .config import CITIES, TZ, TZ_NAME
from .dates import year_chunks
from .http import send

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def fetch_temperatures(
    start: date, end: date, session: requests.Session | None = None
) -> pd.DataFrame:
    """Her şehir için saatlik sıcaklık (°C). Sütunlar: temp_istanbul, ...

    Arşiv birkaç gün geriden gelir; henüz olmayan saatler boş (NaN) döner
    ve atılır. Bir sonraki güncelleme kaldığı yerden devam eder.
    """
    session = session or requests.Session()
    columns = {}
    for city, (lat, lon) in CITIES.items():
        parts = []
        for chunk_start, chunk_end in year_chunks(start, end):
            resp = send(
                session,
                "get",
                ARCHIVE_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": chunk_start.isoformat(),
                    "end_date": chunk_end.isoformat(),
                    "hourly": "temperature_2m",
                    "timezone": TZ_NAME,  # saatleri doğrudan Türkiye saatiyle al
                },
                timeout=60,
            )
            resp.raise_for_status()
            hourly = resp.json()["hourly"]
            index = pd.to_datetime(hourly["time"]).tz_localize(TZ)
            parts.append(pd.Series(hourly["temperature_2m"], index=index, dtype=float))
        columns[f"temp_{city}"] = pd.concat(parts)

    df = pd.DataFrame(columns).dropna(how="all")
    df.index.name = "time"
    return df


def fetch_temperature_forecasts(
    start: date, end: date, session: requests.Session | None = None
) -> pd.DataFrame:
    """Her saat için *bir gün önce yapılmış* sıcaklık tahmini. Sütunlar: tempfc_istanbul, ...

    Neden: Yarını tahmin ederken elimizde yarının ölçülmüş sıcaklığı olmaz,
    yalnızca hava tahmini olur. Modeli gerçek hayattaki koşulla eğitip test
    etmek için Open-Meteo'nun "previous runs" arşivini kullanıyoruz:
    `temperature_2m_previous_day1`, o saat için ~24 saat önce yapılmış tahmin.

    Küçük bir yaklaşıklık: Biz tahmini D günü 10:00'da yapıyoruz; yarının
    saatleri 14–37 saat ilerde. 24 saatlik tahmin bunların ortası, gerçek
    hava tahmini hatasını makul ölçüde yansıtıyor.
    """
    session = session or requests.Session()
    columns = {}
    for city, (lat, lon) in CITIES.items():
        parts = []
        for chunk_start, chunk_end in year_chunks(start, end):
            resp = send(
                session,
                "get",
                PREVIOUS_RUNS_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": chunk_start.isoformat(),
                    "end_date": chunk_end.isoformat(),
                    "hourly": "temperature_2m_previous_day1",
                    "timezone": TZ_NAME,
                },
                timeout=120,
            )
            resp.raise_for_status()
            hourly = resp.json()["hourly"]
            index = pd.to_datetime(hourly["time"]).tz_localize(TZ)
            parts.append(pd.Series(hourly["temperature_2m_previous_day1"], index=index, dtype=float))
        columns[f"tempfc_{city}"] = pd.concat(parts)

    df = pd.DataFrame(columns).dropna(how="all")
    df.index.name = "time"
    return df
