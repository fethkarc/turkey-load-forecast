"""Özellikler ve değerlendirme için testler.

En önemlisi `test_no_leakage`: Tahmin anından (D günü 10:00) sonraki tüketim
verisini silince yarının özellikleri birebir aynı kalmalı. Biri ileride
yanlışlıkla `shift(24)` gibi bir özellik eklerse bu test kırmızıya döner.
"""
import numpy as np
import pandas as pd

from load_forecast.evaluate import TEST_START, TRAIN_END, mape, split
from load_forecast.features import build_features

TZ = "Europe/Istanbul"


def _synthetic_hourly(days: int = 30) -> pd.DataFrame:
    idx = pd.date_range("2024-03-01", periods=days * 24, freq="h", tz=TZ)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(index=idx)
    df["consumption"] = 35000 + 5000 * np.sin(idx.hour / 24 * 2 * np.pi) + rng.normal(0, 300, len(idx))
    for city in ("istanbul", "ankara", "izmir"):
        df[f"tempfc_{city}"] = 10 + rng.normal(0, 3, len(idx))
    return df


def test_no_leakage():
    hourly = _synthetic_hourly()
    issue_time = pd.Timestamp("2024-03-20 10:00", tz=TZ)  # D günü 10:00
    target_day = slice("2024-03-21 00:00", "2024-03-21 23:00")  # D+1

    full = build_features(hourly)

    truncated = hourly.copy()
    truncated.loc[issue_time:, "consumption"] = np.nan  # tahmin anında bilinmeyen her şey
    cut = build_features(truncated)

    feature_cols = [c for c in full.columns if c != "y"]
    pd.testing.assert_frame_equal(full.loc[target_day, feature_cols], cut.loc[target_day, feature_cols])


def test_lags_point_to_right_hours():
    f = build_features(_synthetic_hourly())
    t = pd.Timestamp("2024-03-20 15:00", tz=TZ)
    assert f.loc[t, "lag_48"] == f.loc[t - pd.Timedelta(hours=48), "y"]
    assert f.loc[t, "lag_168"] == f.loc[t - pd.Timedelta(hours=168), "y"]
    assert "lag_24" not in f.columns


def test_heating_cooling_degrees():
    hourly = _synthetic_hourly(days=2)
    for city in ("istanbul", "ankara", "izmir"):
        hourly[f"tempfc_{city}"] = 25.0  # sıcak gün: 25 - 20 = 5 soğutma derecesi
    f = build_features(hourly)
    assert (f["cooling_deg"] == 5.0).all()
    assert (f["heating_deg"] == 0.0).all()


def test_split_is_chronological_and_disjoint():
    idx = pd.date_range("2024-12-30", "2025-01-02", freq="h", tz=TZ)
    df = pd.DataFrame({"y": 1.0}, index=idx)
    train, test = split(df)
    assert train.index.max() <= TRAIN_END < TEST_START <= test.index.min()
    assert len(train) + len(test) == len(df)


def test_mape_ignores_missing():
    actual = pd.Series([100.0, 200.0, 50.0])
    pred = pd.Series([110.0, np.nan, 50.0])
    assert mape(actual, pred) == 5.0  # (%10 + %0) / 2
