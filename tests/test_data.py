"""Veri katmanının ağ gerektirmeyen testleri.

Neden test: Tarih bölme ve ayrıştırma gibi küçük fonksiyonlardaki bir hata
(ör. ayın son gününü atlamak) veride sessiz boşluklar açar ve haftalar sonra
modelde garip sonuçlar olarak ortaya çıkar. Burada hemen yakalanır.
"""
from datetime import date

from load_forecast.dates import month_chunks, year_chunks
from load_forecast.epias import parse_items


def test_month_chunks_cover_range_without_gaps():
    chunks = list(month_chunks(date(2024, 1, 15), date(2024, 3, 10)))
    assert chunks == [
        (date(2024, 1, 15), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),  # artık yıl
        (date(2024, 3, 1), date(2024, 3, 10)),
    ]


def test_year_chunks():
    chunks = list(year_chunks(date(2023, 6, 1), date(2024, 2, 1)))
    assert chunks == [(date(2023, 6, 1), date(2023, 12, 31)), (date(2024, 1, 1), date(2024, 2, 1))]


def test_parse_items_full_timestamp():
    items = [
        {"date": "2024-01-01T00:00:00+03:00", "time": "00:00", "consumption": 30000.5},
        {"date": "2024-01-01T01:00:00+03:00", "time": "01:00", "consumption": 29000.0},
    ]
    s = parse_items(items, ["consumption"], "consumption")
    assert list(s.index.hour) == [0, 1]
    assert s.iloc[1] == 29000.0
    assert str(s.index.tz) == "Europe/Istanbul"


def test_merge_drops_duplicate_hours_even_on_first_run():
    import pandas as pd
    from load_forecast.update import _merge

    idx = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 01:00"]).tz_localize(
        "Europe/Istanbul"
    )
    new = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
    merged = _merge(None, new)
    assert merged.index.is_unique
    assert merged["x"].tolist() == [1.0, 3.0]  # sonraki gelen kazanır


def test_holiday_table_knows_moving_religious_holidays():
    import pandas as pd
    from load_forecast.holidays_tr import holiday_table

    t = holiday_table(2024, 2024)
    # 2024 Ramazan Bayramı: arife 9 Nisan (yarım gün), bayram 10–12 Nisan
    assert t.loc[pd.Timestamp("2024-04-09"), "kind"] == "half_day"
    assert all(t.loc[pd.Timestamp(f"2024-04-{d}"), "religious"] for d in (10, 11, 12))
    assert not t.loc[pd.Timestamp("2024-10-29"), "religious"]  # Cumhuriyet Bayramı milli


def test_parse_items_date_and_separate_hour():
    items = [
        {"date": "2024-01-01T00:00:00+03:00", "time": "00:00", "lep": 31000},
        {"date": "2024-01-01T00:00:00+03:00", "time": "01:00", "lep": 30000},
    ]
    s = parse_items(items, ["lep"], "epias_forecast")
    assert list(s.index.hour) == [0, 1]


def test_drop_unsettled_keeps_only_hours_older_than_three():
    from datetime import datetime

    import pandas as pd

    from load_forecast.config import TZ
    from load_forecast.update import drop_unsettled

    idx = pd.date_range("2026-12-21 08:00", "2026-12-21 13:00", freq="h", tz=TZ)
    df = pd.DataFrame({"consumption": 1.0}, index=idx)
    out = drop_unsettled(df, datetime(2026, 12, 21, 14, 25, tzinfo=TZ))
    assert out.index.max() == pd.Timestamp("2026-12-21 10:00", tz=TZ)
