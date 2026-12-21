"""7. hafta: günlük tahmin.

GitHub Actions bunu her sabah 10:00'da (Türkiye saati) çalıştırır:

    python -m load_forecast.update     # dünkü/bugünkü veriyi indir
    python -m load_forecast.forecast   # modeli eğit, yarının 24 saatini tahmin et

Sonuç data/live/forecasts.parquet dosyasına eklenir; panel bu dosyayı okur.

Neden her gün yeniden eğitiliyor: LightGBM'i 6 yıllık veride eğitmek yaklaşık
bir dakika sürüyor. 6. haftada aylık yeniden eğitimi test ettik; her gün
eğitmek aynı modelin yalnızca bir gün daha yeni veriyle eğitilmiş hâli.

DÜRÜSTLÜK: Bir gün için yapılan ilk tahmin saklanır, sonradan üstüne
yazılmaz. İş akışı elle yeniden çalıştırılsa bile, gerçekleşen tüketim
görüldükten sonra tahmin "düzeltilemez". `issued_at` tahminin yapıldığı anı
kaydeder.

Tohumlama: Canlı tahminler başlamadan önceki dönem için 6. haftanın geriye
dönük testindeki (her ay yeniden eğitilmiş) tahminler eklenir; `source`
sütunu bunları "backtest" olarak işaretler, panel de ayrı gösterir.

    python -m load_forecast.forecast --seed-from-backtest   # bir kez
"""
import argparse
from datetime import datetime

import pandas as pd

from .backtest import BACKTEST_PATH, GBM_PARAMS, GBM_TREES
from .config import DATA_DIR, PROCESSED_DIR, TZ
from .features import build_features
from .gbm import FEATURES_V2, GBMForecaster

LIVE_DIR = DATA_DIR / "live"
FORECASTS_PATH = LIVE_DIR / "forecasts.parquet"

# Bunlardan biri eksikse model sessizce kötü tahmin yapar (LightGBM boş değeri
# "bilinmiyor" diye işler). Eksik veriyle tahmin yayımlamak yerine hata veririz;
# GitHub Actions başarısız olur ve e-posta ile haber verir.
REQUIRED = ["temp_fc", "level", "lag_48_ratio", "lag_168_ratio", "temp_change_168"]


def target_hours(issue_time: pd.Timestamp) -> pd.DatetimeIndex:
    """Tahmin edilen gün: tahmin anının ertesi günü, 00:00–23:00."""
    day = issue_time.tz_convert(TZ).normalize() + pd.Timedelta(days=1)
    return pd.date_range(day, periods=24, freq="h")


def make_forecast(features: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    hours = target_hours(issue_time)
    rows = features.reindex(hours)
    missing = rows[REQUIRED].isna().any()
    if missing.any():
        raise RuntimeError(f"{hours[0]:%d.%m.%Y} için eksik girdi: {list(missing[missing].index)}")

    # Eğitimde yalnızca tahmin anından önce bilinen saatler.
    train = features.loc[: issue_time - pd.Timedelta(hours=1)]
    model = GBMForecaster("ratio", GBM_PARAMS, n_estimators=GBM_TREES, features=FEATURES_V2).fit(train)
    return model.predict(rows).rename("lgbm")


def append_forecast(existing: pd.DataFrame | None, pred: pd.Series,
                    issued_at: pd.Timestamp | None, source: str) -> pd.DataFrame:
    """Yeni tahminleri ekler; o saat için daha önce tahmin varsa ESKİSİ kalır."""
    new = pd.DataFrame({"lgbm": pred.to_numpy(), "source": source}, index=pred.index)
    new["issued_at"] = pd.to_datetime(pd.Series(issued_at, index=new.index), utc=True).dt.tz_convert(TZ)
    if existing is not None:
        new = new[~new.index.isin(existing.index)]
        new = pd.concat([existing, new]) if len(new) else existing
    new.index.name = "time"
    return new.sort_index()


def load_forecasts() -> pd.DataFrame | None:
    return pd.read_parquet(FORECASTS_PATH) if FORECASTS_PATH.exists() else None


def save_forecasts(df: pd.DataFrame) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FORECASTS_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Yarının tüketim tahmini")
    parser.add_argument("--seed-from-backtest", action="store_true",
                        help="Geçmiş dönemi 6. haftanın geriye dönük test tahminleriyle doldur")
    args = parser.parse_args()

    existing = load_forecasts()
    if args.seed_from_backtest:
        bt = pd.read_parquet(BACKTEST_PATH)["lgbm"].dropna()
        save_forecasts(append_forecast(existing, bt, None, "backtest"))
        print(f"Geriye dönük test tahminleri eklendi: {len(bt):,} saat")
        return

    issue_time = pd.Timestamp(datetime.now(TZ))
    hours = target_hours(issue_time)
    if existing is not None and hours.isin(existing.index).all():
        print(f"{hours[0]:%d.%m.%Y} için tahmin zaten var; ilk tahmin korunuyor.")
        return

    hourly = pd.read_parquet(PROCESSED_DIR / "hourly.parquet")
    pred = make_forecast(build_features(hourly), issue_time)
    save_forecasts(append_forecast(existing, pred, issue_time, "live"))
    print(f"{hours[0]:%d.%m.%Y} tahmini kaydedildi ({issue_time:%H:%M}): "
          f"ortalama {pred.mean() / 1000:.1f} GW, tepe {pred.max() / 1000:.1f} GW, saat {pred.idxmax():%H:%M}")


if __name__ == "__main__":
    main()
