"""EPİAŞ Şeffaflık Platformu 2.0'dan saatlik tüketim ve resmi yük tahmini.

İki seri çekiyoruz:
- consumption: gerçek zamanlı tüketim (MWh). Tahmin etmeye çalıştığımız şey.
- epias_forecast: Yük Tahmin Planı (YTP). EPİAŞ'ın kendi gün öncesi tahmini;
  projenin sonunda "resmi tahmine ne kadar yaklaştım" sorusunun cevabı.

Giriş nasıl çalışıyor: Kullanıcı adı ve şifreyle bir "TGT" (Ticket Granting
Ticket) alınır, sonraki her isteğin başlığına bu bilet konur. Bilet yaklaşık
2 saat geçerli; biz güvenli tarafta kalıp 90 dakikada bir yeniliyoruz.
Şifre koda hiç yazılmaz, ortam değişkeninden (.env) okunur.
"""
import os
import time
from datetime import date

import pandas as pd
import requests

from .config import TZ
from .dates import month_chunks

AUTH_URL = "https://giris.epias.com.tr/cas/v1/tickets"
BASE_URL = "https://seffaflik.epias.com.tr/electricity-service/v1/consumption/data"
TICKET_LIFETIME_S = 90 * 60

# seri adı -> (uç nokta, yanıtta değerin bulunabileceği alan adları)
SERIES = {
    "consumption": ("realtime-consumption", ["consumption"]),
    "epias_forecast": ("load-estimation-plan", ["lep", "loadEstimationPlan"]),
}


class EpiasClient:
    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        session: requests.Session | None = None,
    ):
        self.username = username or os.environ.get("EPIAS_USERNAME")
        self.password = password or os.environ.get("EPIAS_PASSWORD")
        if not self.username or not self.password:
            raise RuntimeError(
                "EPIAS_USERNAME ve EPIAS_PASSWORD tanımlı değil. "
                ".env.example dosyasını .env olarak kopyalayıp doldurun."
            )
        self.session = session or requests.Session()
        self._ticket: str | None = None
        self._ticket_at = 0.0

    def _get_ticket(self) -> str:
        if self._ticket and time.monotonic() - self._ticket_at < TICKET_LIFETIME_S:
            return self._ticket
        resp = self.session.post(
            AUTH_URL,
            data={"username": self.username, "password": self.password},
            headers={"Accept": "text/plain"},
            timeout=30,
        )
        if resp.status_code in (400, 401):
            raise RuntimeError("EPİAŞ girişi reddedildi: kullanıcı adı veya şifre hatalı.")
        resp.raise_for_status()
        self._ticket = resp.text.strip()
        self._ticket_at = time.monotonic()
        return self._ticket

    def _post_with_retry(self, url: str, body: dict, attempts: int = 6) -> requests.Response:
        """İstek sınırına (429) ya da geçici sunucu hatasına takılınca bekleyip yeniden dener.

        Neden: EPİAŞ kısa sürede çok istek gelince 429 "Too Many Requests"
        döndürüyor. Bekleme süresi her denemede ikiye katlanır (5, 10, 20 sn...);
        buna "üstel geri çekilme" (exponential backoff) denir.
        """
        for attempt in range(attempts):
            resp = self.session.post(
                url,
                json=body,
                headers={"TGT": self._get_ticket(), "Accept": "application/json"},
                timeout=60,
            )
            if resp.status_code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 5 * 2**attempt
            print(f"  sunucu {resp.status_code} döndü, {wait} sn bekleniyor...")
            time.sleep(wait)
        raise AssertionError("ulaşılamaz")

    def fetch(self, series: str, start: date, end: date) -> pd.Series:
        """[start, end] günleri için saatlik seri. Aralık aylara bölünüp çekilir."""
        path, fields = SERIES[series]
        parts = []
        for chunk_start, chunk_end in month_chunks(start, end):
            body = {
                "startDate": f"{chunk_start.isoformat()}T00:00:00+03:00",
                "endDate": f"{chunk_end.isoformat()}T23:00:00+03:00",
            }
            resp = self._post_with_retry(f"{BASE_URL}/{path}", body)
            parts.append(parse_items(resp.json().get("items", []), fields, series))
            print(f"  {series}: {chunk_start:%Y-%m} alındı ({len(parts[-1])} saat)")
            time.sleep(1.0)  # sunucuya nazik davran: istek sınırı var
        parts = [p for p in parts if not p.empty]
        if not parts:
            return pd.Series(dtype=float, name=series)
        # Resmi tahmin her ayın sonunda ertesi günü de verdiği için parçalar
        # üst üste biner. Aynı saat iki kez gelirse sonraki parçanınki kalır.
        combined = pd.concat(parts)
        return combined[~combined.index.duplicated(keep="last")].sort_index()


def parse_items(items: list[dict], fields: list[str], name: str) -> pd.Series:
    """API'nin döndürdüğü kayıt listesini saat indeksli bir seriye çevirir.

    Alan adını bir listeden arıyoruz; API alan adını değiştirirse hata mesajı
    gelen alanları gösterir, düzeltmesi tek satır olur.
    """
    if not items:
        return pd.Series(dtype=float, name=name)
    df = pd.DataFrame(items)
    field = next((f for f in fields if f in df.columns), None)
    if field is None:
        raise KeyError(f"{name}: beklenen alan {fields} yok; gelen alanlar: {list(df.columns)}")

    index = pd.to_datetime(df["date"], utc=True).dt.tz_convert(TZ)
    # Bazı uç noktalar "date" alanında yalnızca günü, saati ise ayrı bir
    # "time"/"hour" alanında verir. Öyleyse saati ekle.
    hour_col = next((c for c in ("time", "hour") if c in df.columns), None)
    if hour_col and (index.dt.hour == 0).all() and df[hour_col].nunique() > 1:
        hours = df[hour_col].astype(str).str.slice(0, 2).astype(int)
        index = index + pd.to_timedelta(hours, unit="h")

    series = pd.Series(df[field].astype(float).to_numpy(), index=pd.DatetimeIndex(index), name=name)
    series.index.name = "time"
    return series[~series.index.duplicated(keep="last")]
