"""Veri bölmesi ve hata ölçümü: bütün modeller aynı cetvelle ölçülsün.

ZAMANA GÖRE BÖLME
-----------------
Zaman serisinde veriyi rastgele karıştırıp bölmek, modele "geleceği"
göstermek demektir: 2025 Temmuz'unu tahmin ederken 2025 Ağustos'undan
örnekler eğitimde olur. Sonuç sahte biçimde iyi görünür. Biz kesin bir
tarihle bölüyoruz: eğitim hep geçmiş, test hep gelecek.

    eğitim:  hava tahmini arşivinin başı (Mart 2021) – 31.12.2024
    test:    01.01.2025 – bugün   (~2 yıl, her mevsim ve 4 dini bayram)

4. haftada LightGBM'in ayarlarını seçmek için eğitimin son 6 ayını ayrıca
"doğrulama" olarak ayıracağız; test dönemine model seçimi bitene kadar
dokunulmaz. 6. haftada tek bir bölme yerine kayan pencereli doğrulama gelecek.
"""
import pandas as pd

from .config import BAD_EPIAS_FORECAST_DAYS, TZ

TRAIN_END = pd.Timestamp("2024-12-31 23:00", tz=TZ)
TEST_START = pd.Timestamp("2025-01-01 00:00", tz=TZ)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eğitim ve test tablolarını döndürür (satırlar kesişmez)."""
    return df.loc[:TRAIN_END], df.loc[TEST_START:]


def mape(actual: pd.Series, pred: pd.Series) -> float:
    """Ortalama mutlak yüzde hata (%). Yalnızca iki tarafın da dolu olduğu saatler."""
    m = actual.notna() & pred.notna()
    return float(((actual[m] - pred[m]).abs() / actual[m]).mean() * 100)


def comparison_mask(df: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.Series:
    """Bütün tahminlerin dolu olduğu saatler.

    Neden: Modelleri farklı saat kümeleri üzerinde ölçersek karşılaştırma
    adil olmaz (biri kolay günleri, öbürü zor günleri kaçırmış olabilir).
    """
    m = df["y"].notna()
    for p in preds.values():
        m &= p.reindex(df.index).notna()
    return m


def results_table(df: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.DataFrame:
    """Her model için MAPE: tüm saatler, normal günler, bayram/arife günleri."""
    m = comparison_mask(df, preds)
    special = (df["is_religious_holiday"] + df["is_national_holiday"] + df["is_half_day"]) > 0
    rows = {}
    for name, p in preds.items():
        p = p.reindex(df.index)
        rows[name] = {
            "MAPE (%)": mape(df.loc[m, "y"], p[m]),
            "normal günler (%)": mape(df.loc[m & ~special, "y"], p[m & ~special]),
            "bayram/arife (%)": mape(df.loc[m & special, "y"], p[m & special]),
        }
    table = pd.DataFrame(rows).T.round(2)
    table.attrs["hours"] = int(m.sum())
    return table


def epias_benchmark(hourly: pd.DataFrame) -> pd.Series:
    """EPİAŞ resmi tahmini, bozuk olduğu bilinen günler çıkarılmış hâliyle."""
    s = hourly["epias_forecast"].copy()
    for day in BAD_EPIAS_FORECAST_DAYS:
        s.loc[day] = float("nan")
    return s
