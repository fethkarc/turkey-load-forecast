"""Uzun tarih aralıklarını küçük parçalara bölen yardımcılar.

Neden: API'ler tek istekte beş yıllık saatlik veri (~44.000 satır) vermeyi
sevmez; zaman aşımı ya da limit hatası alırız. Aralığı aylara veya yıllara
bölüp sırayla isteriz.
"""
from datetime import date, timedelta
from typing import Iterator


def month_chunks(start: date, end: date) -> Iterator[tuple[date, date]]:
    """[start, end] aralığını takvim aylarına böler (iki uç da dahil)."""
    cur = start
    while cur <= end:
        next_month = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        chunk_end = min(next_month - timedelta(days=1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def year_chunks(start: date, end: date) -> Iterator[tuple[date, date]]:
    """[start, end] aralığını takvim yıllarına böler (iki uç da dahil)."""
    cur = start
    while cur <= end:
        chunk_end = min(date(cur.year, 12, 31), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)
