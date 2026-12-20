"""Modele girecek özellikler (features).

TAHMİN ANI KURALI (sızıntıyı önleyen tek kural)
------------------------------------------------
Yarının (D+1) 24 saatlik tahmini bugün (D) saat 10:00'da yapılır. Bu,
gerçek hayatla aynı: gün öncesi piyasası D günü 12:30'da kapanır, EPİAŞ'ın
resmi tahmini de bundan önce yayımlanır.

D günü 10:00'da elimizde ne var?
- Tüketim: D günü 09:00'a kadar. Yani D+1'in her saati için
  * "2 gün önceki aynı saat"  (lag_48)  -> D-1, tamamı biliniyor  ✓
  * "geçen haftanın aynı saati" (lag_168) -> D-6, biliniyor        ✓
  * "dünün aynı saati" (lag_24) -> D günü, akşam saatleri henüz yok ✗
  Bu yüzden lag_24 KULLANMIYORUZ. Keşif analizindeki "dünün aynı saati"
  naif tahmini aslında bu kurala uymuyordu; burada düzeltiyoruz.
- Sıcaklık: D+1'in ölçülmüş sıcaklığı yok, yalnızca hava tahmini var
  (tempfc_* sütunları, bir gün önce yapılmış tahminler).
- Takvim ve bayramlar: önceden biliniyor ✓
"""
import numpy as np
import pandas as pd

from .holidays_tr import holiday_table

CITIES = ("istanbul", "ankara", "izmir")

# Keşif analizinde tüketimin en düşük olduğu aralık ~14–20 °C idi.
# Bu eşiklerin altı "ısıtma", üstü "soğutma" ihtiyacı sayılır.
HEATING_BASE_C = 15.0
COOLING_BASE_C = 20.0


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """hourly.parquet tablosundan saatlik özellik tablosu üretir.

    Dönen tablo: hedef `y` (tüketim, MWh) + özellik sütunları. Hiçbir özellik
    tahmin anından (D günü 10:00) sonra öğrenilen bir bilgiye dayanmaz.
    """
    df = pd.DataFrame(index=hourly.index)
    df["y"] = hourly["consumption"]

    # --- Takvim ---
    df["hour"] = df.index.hour
    df["dow"] = df.index.day_of_week  # 0 = Pazartesi
    df["month"] = df.index.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    # --- Bayramlar ---
    days = df.index.normalize().tz_localize(None)
    hol = holiday_table(df.index.year.min(), df.index.year.max())
    kind = pd.Series(days.map(hol["kind"]), index=df.index)
    religious = pd.Series(days.map(hol["religious"]), index=df.index).eq(True)  # bayram değilse NaN -> False
    df["is_religious_holiday"] = ((kind == "holiday") & religious).astype(int)
    df["is_national_holiday"] = ((kind == "holiday") & ~religious).astype(int)
    df["is_half_day"] = (kind == "half_day").astype(int)

    # --- Sıcaklık (bir gün önceki hava tahmini) ---
    temp_fc = hourly[[f"tempfc_{c}" for c in CITIES]].mean(axis=1)
    df["temp_fc"] = temp_fc
    # Tüketim günün ortalama sıcaklığına tepki veriyor (binalar yavaş ısınıp
    # soğur), bu yüzden ısıtma/soğutma derecelerini günlük ortalamadan hesaplıyoruz.
    daily_temp = temp_fc.groupby(days).transform("mean")
    df["heating_deg"] = np.clip(HEATING_BASE_C - daily_temp, 0, None)
    df["cooling_deg"] = np.clip(daily_temp - COOLING_BASE_C, 0, None)

    # --- Gecikmeli tüketim (yalnızca tahmin anında bilinenler) ---
    # shift saat sayısıyla çalışır; saatlerin kesintisiz olduğunu keşif
    # analizinde doğrulamıştık.
    df["lag_48"] = df["y"].shift(48)
    df["lag_168"] = df["y"].shift(168)
    # Geçen hafta bayramsa lag_168 yanıltıcıdır; model bunu bilsin.
    df["lag_168_was_holiday"] = (
        (df["is_religious_holiday"] + df["is_national_holiday"]).shift(168).fillna(0).astype(int)
    )
    return df
