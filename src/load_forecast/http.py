"""Dış servislere istek: geçici kesintide bekleyip yeniden dener.

Neden ayrı dosya: 27-28.12.2026'da günlük güncelleme iki kez üst üste düştü ve
panel eski veride kaldı. Aynı adım birkaç saat sonra sorunsuz çalıştı. O güne
kadar yalnızca EPİAŞ veri istekleri yeniden deneniyordu; EPİAŞ girişi, hava
durumu ve bağlantı kopması tek denemede bütün günü düşürüyordu.
"""
import time

import requests

RETRY_STATUS = (429, 500, 502, 503, 504)


def send(session, method: str, url: str, attempts: int = 6, **kwargs) -> requests.Response:
    """İsteği gönderir; kalıcı hatayı (ör. 401) bekletmeden çağırana döndürür.

    Bekleme her denemede ikiye katlanır (5, 10, 20 sn...); buna "üstel geri
    çekilme" (exponential backoff) denir. Son denemede de olmazsa hata yükselir.
    """
    for attempt in range(attempts):
        last = attempt == attempts - 1
        wait = 5 * 2**attempt
        try:
            resp = getattr(session, method)(url, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as error:
            if last:
                raise
            reason = type(error).__name__
        else:
            if resp.status_code not in RETRY_STATUS or last:
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = int(retry_after)
            reason = f"sunucu {resp.status_code} döndü"
        print(f"  {reason}, {wait} sn bekleniyor...", flush=True)
        time.sleep(wait)
    raise AssertionError("ulaşılamaz")
