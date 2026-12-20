"""3. hafta: basit modeller. Sonraki modellerin geçmesi gereken çıta bunlar.

1. Naif (geçen hafta): yarının her saati = geçen haftanın aynı saati.
2. Doğrusal regresyon, iki sürüm:
   a. Takvim + sıcaklık: "Saat 14, Salı, Temmuz, 28 °C ise tüketim şu."
   b. a + gecikmeli tüketim: a'ya "2 gün önce ve geçen hafta bu saatte ne kadardı" eklenir.

Neden iki sürüm: (a) tüketimin yıllar içindeki artışını göremez; sabit bir
"ortalama Temmuz Salısı" öğrenir. (b) güncel seviyeyi gecikmeli değerlerden
alır. Aradaki fark, gecikmeli değerlerin ne kadar önemli olduğunu gösterir.
"""
import pandas as pd
from sklearn.linear_model import LinearRegression

CALENDAR = ["hour", "dow", "month"]  # kategorik: one-hot kodlanacak
HOLIDAY = ["is_religious_holiday", "is_national_holiday", "is_half_day"]
WEATHER = ["heating_deg", "cooling_deg"]
LAGS = ["lag_48", "lag_168", "lag_168_was_holiday"]


def naive_weekly(df: pd.DataFrame) -> pd.Series:
    return df["lag_168"].rename("naive_weekly")


def _design(df: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    """Kategorik takvim sütunlarını one-hot (0/1) sütunlara çevirir.

    Neden one-hot: "saat" sütununu 0–23 sayısı olarak verirsek doğrusal model
    "saat 20, saat 10'un iki katı tüketir" gibi anlamsız bir ilişki arar.
    Her saat için ayrı bir 0/1 sütunu, her saate kendi katsayısını verir.
    `drop_first` bir sütunu atar; atılan kategori "referans" olur.
    """
    cats = pd.get_dummies(df[CALENDAR].astype("category"), drop_first=True, dtype=float)
    return pd.concat([cats, df[numeric]], axis=1)


class LinearBaseline:
    def __init__(self, use_lags: bool):
        self.numeric = HOLIDAY + WEATHER + (LAGS if use_lags else [])
        self.model = LinearRegression()
        self.columns: list[str] | None = None

    def fit(self, train: pd.DataFrame) -> "LinearBaseline":
        data = train.dropna(subset=["y", *self.numeric])
        X = _design(data, self.numeric)
        self.columns = list(X.columns)
        self.model.fit(X, data["y"])
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        ok = df[self.numeric].notna().all(axis=1)
        X = _design(df, self.numeric).reindex(columns=self.columns, fill_value=0.0)
        pred = pd.Series(float("nan"), index=df.index)
        pred[ok] = self.model.predict(X[ok])
        return pred

    def coefficients(self) -> pd.Series:
        return pd.Series(self.model.coef_, index=self.columns)
