"""4. hafta: LightGBM ile gün öncesi tahmin.

LightGBM nedir? Yüzlerce küçük karar ağacını sırayla kurar; her yeni ağaç,
öncekilerin yaptığı hataları düzeltmeye çalışır ("gradient boosting").
Doğrusal modelden farkı: "Pazar sabahı 08:00 ve bayramdan sonraki ilk gün"
gibi özelliklerin *birlikte* etkisini kendiliğinden öğrenir.

İki hedef seçeneği:
- target="ratio" (varsayılan): Model y / level oranını tahmin eder, sonra
  level ile çarparız. Tüketim yıllar içinde artsa da oran aynı aralıkta kalır.
- target="raw": Model doğrudan MWh tahmin eder. Ağaçlar eğitimde gördükleri
  en yüksek değerin üstüne çıkamadığı için artan tüketimde geride kalır.
  Karşılaştırma için tutuyoruz.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

FEATURES = [
    # takvim
    "hour", "dow", "month", "is_weekend",
    # bayramlar
    "is_religious_holiday", "is_national_holiday", "is_half_day", "is_bridge",
    "days_to_religious", "days_since_religious",
    # hava (bir gün önceki tahmin)
    "temp_fc", "heating_deg", "cooling_deg",
    # gecikmeli tüketim, seviyeye oranlanmış
    "lag_48_ratio", "lag_168_ratio", "lag_336_ratio",
    "lag_48_was_holiday", "lag_168_was_holiday",
]
RAW_EXTRA = ["lag_48", "lag_168"]  # ham hedefte oranlar yerine MWh değerleri de verilir

# 6. hafta hata analizinden: geçen haftaya göre sıcaklık değişimi. Kayan pencereli
# testte LightGBM'in hatasını %2,23'ten %2,03'e indirdi. FEATURES (4. hafta) ayrı
# tutuluyor ki 03 ve 04 notebook'ları aynı sonuçları üretmeye devam etsin.
TEMP_CHANGE = ["temp_change_168", "heating_change_168", "cooling_change_168"]
FEATURES_V2 = FEATURES + TEMP_CHANGE

DEFAULT_PARAMS = {
    "objective": "l1",          # mutlak hata: MAPE'ye yakın, aykırı günlere daha az duyarlı
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,    # her ağaç özelliklerin rastgele %80'ini görür -> ezberi azaltır
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 42,
}


class GBMForecaster:
    def __init__(self, target: str = "ratio", params: dict | None = None, n_estimators: int = 5000,
                 halflife_days: float | None = None, features: list[str] | None = None):
        """halflife_days: Eğitim örneklerine yeniliğe göre ağırlık. Örneğin 365 ise
        bir yıl önceki bir saat, en yeni saatin yarısı kadar ağırlık alır.

        Neden (6. hafta hata analizi): Kış tüketiminin soğuğa duyarlılığı
        2021–2022'den 2025–2026'ya iki katına çıktı. Bütün yıllar eşit
        ağırlıktaysa model soğuğa eski yılların zayıf tepkisini veriyor.
        Sonuç: Denendi, işe yaramadı (kayan pencerede %2,23 -> %2,26). Seçenek
        olarak duruyor; varsayılan kapalı.
        """
        assert target in ("ratio", "raw")
        self.target = target
        self.halflife_days = halflife_days
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.n_estimators = n_estimators
        self.features = list(features or FEATURES) + (RAW_EXTRA if target == "raw" else [])
        self.model: lgb.Booster | None = None
        self.best_iteration: int | None = None

    def _xy(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        data = df.dropna(subset=["y", "level", "temp_fc"])
        y = data["y"] / data["level"] if self.target == "ratio" else data["y"]
        return data[self.features], y

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None) -> "GBMForecaster":
        """valid verilirse erken durdurma: doğrulama hatası 200 tur iyileşmezse durur.

        Neden erken durdurma: Ağaç sayısı arttıkça model eğitim verisini
        ezberlemeye başlar. Doğrulama dönemi (eğitimde görülmeyen ama testten
        önce gelen 6 ay) en iyi ağaç sayısını seçmemizi sağlar.
        """
        X, y = self._xy(train)
        weight = None
        if self.halflife_days:
            age_days = (X.index.max() - X.index).total_seconds() / 86400
            weight = 0.5 ** (np.asarray(age_days) / self.halflife_days)
        dtrain = lgb.Dataset(X, y, weight=weight, categorical_feature=["dow", "month"])
        callbacks = [lgb.log_evaluation(0)]
        valid_sets = []
        if valid is not None:
            Xv, yv = self._xy(valid)
            valid_sets = [lgb.Dataset(Xv, yv, reference=dtrain)]
            callbacks.append(lgb.early_stopping(200, verbose=False))
        self.model = lgb.train(self.params, dtrain, num_boost_round=self.n_estimators,
                               valid_sets=valid_sets, callbacks=callbacks)
        self.best_iteration = self.model.best_iteration or self.model.current_iteration()
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        ok = df[["level", "temp_fc"]].notna().all(axis=1)
        pred = pd.Series(np.nan, index=df.index)
        raw = self.model.predict(df.loc[ok, self.features], num_iteration=self.best_iteration)
        pred[ok] = raw * df.loc[ok, "level"] if self.target == "ratio" else raw
        return pred

    def importance(self) -> pd.Series:
        """Her özelliğin toplam katkısı (gain): ağaçlarda yaptığı bölmelerin hatayı ne kadar azalttığı."""
        gain = self.model.feature_importance("gain")
        return pd.Series(gain / gain.sum() * 100, index=self.features).sort_values(ascending=False)
