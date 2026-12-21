"""6. hafta: kayan pencereli (genişleyen pencereli) geriye dönük test.

4. ve 5. haftalarda modeli 2024 sonuna kadarki veriyle BİR KEZ eğitip iki yıl
boyunca hiç güncellemedik. Gerçek hayatta öyle yapılmaz; model düzenli olarak
yeni veriyle yeniden eğitilir. Bu modül bunu taklit ediyor:

    Ocak 2025'i tahmin et   <- 2024 Aralık sonuna kadarki veriyle eğitilmiş model
    Şubat 2025'i tahmin et  <- 2025 Ocak sonuna kadarki veriyle eğitilmiş model
    ...
    Aralık 2026'yı tahmin et <- 2026 Kasım sonuna kadarki veriyle eğitilmiş model

Her ay eğitim penceresi bir ay genişler ("genişleyen pencere"). Her model
yalnızca kendi ayının tahminlerini üretir; sonuçlar birleştirilip tek bir
seri olarak ölçülür.

SIZINTI: Ayın ilk günü (D+1) için tahmin bir önceki günün (D) 10:00'unda
yapılır. O anda tüketimi bilinen son tam gün D-1'dir. Bu yüzden ayın
modeli, ay başından 2 gün öncesine kadarki satırlarla eğitilir.

Ayarlar (ağaç sayısı, ağ boyutu, tur sayısı) 4. ve 5. haftada doğrulama
döneminde seçilen değerlerde SABİT tutulur; her ay yeniden ayar aranmaz.

Çalıştırma (~45 dakika, sonuç data/processed/backtest.parquet):
    python -m load_forecast.backtest
"""
import time

import pandas as pd

from .baselines import LinearBaseline, naive_weekly
from .config import PROCESSED_DIR
from .evaluate import TEST_START, epias_benchmark
from .features import build_features
from .gbm import FEATURES_V2, GBMForecaster

# 4. ve 5. haftada doğrulama döneminde seçilen ayarlar.
GBM_PARAMS = {"objective": "l2", "num_leaves": 63}
GBM_V1_TREES = 1862  # 4. haftanın özellikleri (FEATURES)
GBM_TREES = 1805     # 6. hafta: + sıcaklık değişimi (FEATURES_V2); doğrulamada 1570 × 1,15
# 6. hafta denemesi: yeni verilere ağırlık (yarılanma 365 gün; doğrulamada seçildi, 1856 × 1,15).
GBM_RECENT_HALFLIFE = 365
GBM_RECENT_TREES = 2134
MLP_CONFIG = {"hidden": (256, 128), "dropout": 0.1}
MLP_EPOCHS = [34, 33, 19]

BACKTEST_PATH = PROCESSED_DIR / "backtest.parquet"


def month_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(start.normalize(), end, freq="MS", tz=start.tz))


def train_cutoff(month_start: pd.Timestamp) -> pd.Timestamp:
    """Ayın modeli için eğitimde kullanılabilecek son saat: ay başından 2 gün önceki günün 23:00'ı."""
    return month_start - pd.Timedelta(days=1) - pd.Timedelta(hours=1)


def run_backtest(features: pd.DataFrame, use_mlp: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Her ay için modelleri yeniden eğitip o ayı tahmin eder. Sütun başına bir model:

    naive, linear       3. haftanın çıtaları
    lgbm_v1, mlp        4. ve 5. haftanın modelleri (aynı özellikler)
    lgbm_recent         lgbm_v1 + yeni verilere ağırlık (denendi, işe yaramadı)
    lgbm                lgbm_v1 + sıcaklık değişimi özellikleri (son model)
    ensemble_v1         (lgbm_v1 + mlp) / 2
    ensemble            (lgbm + mlp) / 2
    """
    end = features["y"].last_valid_index()
    parts = []
    for ms in month_starts(TEST_START, end):
        t0 = time.time()
        me = min(ms + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1), end)
        train = features.loc[: train_cutoff(ms)]
        month = features.loc[ms:me]

        out = pd.DataFrame(index=month.index)
        out["naive"] = naive_weekly(month)
        out["linear"] = LinearBaseline(use_lags=True).fit(train).predict(month)
        out["lgbm_v1"] = GBMForecaster("ratio", GBM_PARAMS, n_estimators=GBM_V1_TREES).fit(train).predict(month)
        out["lgbm_recent"] = GBMForecaster("ratio", GBM_PARAMS, n_estimators=GBM_RECENT_TREES,
                                           halflife_days=GBM_RECENT_HALFLIFE).fit(train).predict(month)
        out["lgbm"] = GBMForecaster("ratio", GBM_PARAMS, n_estimators=GBM_TREES,
                                    features=FEATURES_V2).fit(train).predict(month)
        if use_mlp:
            from .nn import MLPForecaster  # torch yalnızca burada gerekir; panel ve günlük tahmin torch'suz çalışır
            out["mlp"] = MLPForecaster(**MLP_CONFIG).fit(train, epochs=MLP_EPOCHS).predict(month)
            out["ensemble_v1"] = (out["lgbm_v1"] + out["mlp"]) / 2
            out["ensemble"] = (out["lgbm"] + out["mlp"]) / 2
        parts.append(out)
        if verbose:
            print(f"{ms:%Y-%m}: eğitim {len(train):,} saat, {time.time() - t0:.0f} sn", flush=True)
    return pd.concat(parts)


def main() -> None:
    hourly = pd.read_parquet(PROCESSED_DIR / "hourly.parquet")
    features = build_features(hourly)
    preds = run_backtest(features)
    preds["y"] = features["y"]
    preds["epias"] = epias_benchmark(hourly).reindex(preds.index)
    preds.to_parquet(BACKTEST_PATH)
    print(f"Kaydedildi: {BACKTEST_PATH}")


if __name__ == "__main__":
    main()
