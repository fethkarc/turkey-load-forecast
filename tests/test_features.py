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


def test_bridge_rule():
    from load_forecast.features import day_calendar
    from load_forecast.holidays_tr import holiday_table

    cal = day_calendar(holiday_table(2024, 2025), pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31"))
    # 2024: arife Salı 9 Nisan, bayram Çar–Cuma -> Pazartesi 8 Nisan hafta sonu ile arife arasında sıkışmış
    assert cal.loc["2024-04-08", "is_bridge"] == 1
    # 2025: bayram Paz–Salı, ardından Çar–Cuma 3 iş günü -> kurala göre köprü değil
    assert cal.loc["2025-04-02", "is_bridge"] == 0
    # Sıradan bir iş günü
    assert cal.loc["2024-03-13", "is_bridge"] == 0
    # Bayrama uzaklık: 9 Nisan arife, 8 Nisan'dan 1 gün uzakta
    assert cal.loc["2024-04-08", "days_to_religious"] == 1
    assert cal.loc["2024-04-15", "days_since_religious"] == 3  # son bayram günü 12 Nisan


def test_level_uses_only_days_up_to_d_minus_1():
    hourly = _synthetic_hourly()
    f = build_features(hourly)
    t = pd.Timestamp("2024-03-25 05:00", tz=TZ)  # D+1 = 25 Mart -> pencere 11–23 Mart
    window = hourly.loc["2024-03-10":"2024-03-23", "consumption"]
    daily = window.groupby(window.index.date).mean()
    assert np.isclose(f.loc[t, "level"], daily.mean())


def test_gbm_fits_and_predicts():
    from load_forecast.gbm import GBMForecaster

    f = build_features(_synthetic_hourly(days=60))
    train, test = f.loc[:"2024-04-15"], f.loc["2024-04-16":]
    model = GBMForecaster("ratio", n_estimators=20).fit(train)
    pred = model.predict(test)
    assert pred.notna().all()
    assert ((pred - test["y"]).abs() / test["y"]).mean() < 0.2


def test_mlp_fits_predicts_and_scales_only_on_train():
    from load_forecast.nn import NUMERIC, MLPForecaster

    f = build_features(_synthetic_hourly(days=60))
    train, test = f.loc[:"2024-04-15"], f.loc["2024-04-16":]
    model = MLPForecaster(hidden=(16,), max_epochs=5, seeds=(0,)).fit(train, epochs=[5])
    # Standartlaştırma istatistikleri yalnızca eğitimden gelmeli (testten sızıntı yok).
    clean = train.dropna(subset=["y", "level", "temp_fc"])
    assert np.allclose(model.mean_, clean[NUMERIC].mean().to_numpy())
    pred = model.predict(test)
    ok = test["lag_336_ratio"].notna()
    assert pred[ok].notna().all()
    assert ((pred[ok] - test.loc[ok, "y"]).abs() / test.loc[ok, "y"]).mean() < 0.3


def test_backtest_train_cutoff_respects_issue_time():
    from load_forecast.backtest import month_starts, train_cutoff

    ms = pd.Timestamp("2025-03-01", tz=TZ)
    # 1 Mart'ın tahmini 28 Şubat 10:00'da yapılır; o anda bilinen son tam gün 27 Şubat.
    assert train_cutoff(ms) == pd.Timestamp("2025-02-27 23:00", tz=TZ)
    starts = month_starts(pd.Timestamp("2025-01-01", tz=TZ), pd.Timestamp("2025-04-15", tz=TZ))
    assert [s.month for s in starts] == [1, 2, 3, 4]


def test_live_forecast_trains_only_on_known_hours_and_keeps_first():
    from load_forecast import forecast as F

    f = build_features(_synthetic_hourly(days=60))
    issue = pd.Timestamp("2024-04-20 10:00", tz=TZ)
    hours = F.target_hours(issue)
    assert hours[0] == pd.Timestamp("2024-04-21 00:00", tz=TZ) and len(hours) == 24

    # Tahmin anından sonraki tüketim değişse bile tahmin aynı kalmalı.
    F.GBM_TREES, old = 20, F.GBM_TREES
    try:
        p1 = F.make_forecast(f, issue)
        f2 = f.copy()
        f2.loc[issue:, "y"] = 0.0
        p2 = F.make_forecast(f2, issue)
    finally:
        F.GBM_TREES = old
    pd.testing.assert_series_equal(p1, p2)
    assert p1.notna().all()

    # İkinci tahmin ilkinin üstüne yazmaz.
    first = F.append_forecast(None, p1, issue, "live")
    second = F.append_forecast(first, p1 * 2, issue + pd.Timedelta(hours=5), "live")
    pd.testing.assert_frame_equal(first, second)


def test_live_forecast_refuses_missing_inputs():
    import pytest
    from load_forecast import forecast as F

    f = build_features(_synthetic_hourly(days=60))
    issue = pd.Timestamp("2024-04-20 10:00", tz=TZ)
    f.loc["2024-04-21 05:00", "temp_fc"] = np.nan
    with pytest.raises(RuntimeError, match="eksik girdi"):
        F.make_forecast(f, issue)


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
