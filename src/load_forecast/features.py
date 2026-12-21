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
- Tüketim seviyesi (`level`): D-14 … D-1 günlerinin ortalaması ✓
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
    # Bir sonraki yılın bayramları da gerekli: Aralık sonunda "bayrama kaç gün var" sorusu için.
    hol = holiday_table(df.index.year.min(), df.index.year.max() + 1)
    cal = day_calendar(hol, days.min(), days.max())
    for col in ("is_religious_holiday", "is_national_holiday", "is_half_day", "is_bridge",
                "days_to_religious", "days_since_religious"):
        df[col] = days.map(cal[col]).to_numpy()

    # --- Sıcaklık (bir gün önceki hava tahmini) ---
    temp_fc = hourly[[f"tempfc_{c}" for c in CITIES]].mean(axis=1)
    df["temp_fc"] = temp_fc
    # Tüketim günün ortalama sıcaklığına tepki veriyor (binalar yavaş ısınıp
    # soğur), bu yüzden ısıtma/soğutma derecelerini günlük ortalamadan hesaplıyoruz.
    daily_temp = temp_fc.groupby(days).transform("mean")
    df["heating_deg"] = np.clip(HEATING_BASE_C - daily_temp, 0, None)
    df["cooling_deg"] = np.clip(daily_temp - COOLING_BASE_C, 0, None)
    # Geçen haftaya göre değişim (6. hafta hata analizi): Model lag_168'den
    # geçen haftanın tüketimini biliyor ama o günkü havayı bilmiyordu; "bu hafta
    # 8 derece daha soğuk" diyemiyordu. Geçen haftanın değeri de bir gün önceki
    # tahminden alınıyor, tahmin anında zaten saklanmış durumda.
    df["temp_change_168"] = daily_temp - daily_temp.shift(168)
    df["heating_change_168"] = df["heating_deg"] - df["heating_deg"].shift(168)
    df["cooling_change_168"] = df["cooling_deg"] - df["cooling_deg"].shift(168)

    # --- Gecikmeli tüketim (yalnızca tahmin anında bilinenler) ---
    # shift saat sayısıyla çalışır; saatlerin kesintisiz olduğunu keşif
    # analizinde doğrulamıştık.
    df["lag_48"] = df["y"].shift(48)
    df["lag_168"] = df["y"].shift(168)
    # Geçen hafta (ya da 2 gün önce) bayramsa gecikmeli değer yanıltıcıdır; model bunu bilsin.
    off = df["is_religious_holiday"] + df["is_national_holiday"] + df["is_half_day"] + df["is_bridge"]
    df["lag_168_was_holiday"] = (off.shift(168).fillna(0) > 0).astype(int)
    df["lag_48_was_holiday"] = (off.shift(48).fillna(0) > 0).astype(int)

    # --- Seviye: son 14 günün normal günlerinin ortalama tüketimi ---
    # Neden: Tüketim yıldan yıla artıyor. Ağaç modelleri (LightGBM) eğitimde
    # görmediği seviyelere çıkamaz; 2026'nın rekorlarını 2024'ün verisiyle
    # tahmin edemez. Bu yüzden modele mutlak tüketimi değil "seviyeye oranı"
    # tahmin ettireceğiz: y / level ≈ 1,1 gibi, yıllar boyunca aynı aralıkta
    # kalan bir sayı. Sonra level ile çarpıp MWh'ye geri döneriz.
    # Tahmin anı: D+1 için D-14 … D-1 günleri kullanılır (D-1 tamamen bilinir).
    # Neden 14 gün: 9 günlük bayram tatillerinden sonra 7 günlük pencerede
    # neredeyse hiç normal gün kalmıyordu.
    daily = df["y"].groupby(days).mean()
    daily = daily.reindex(pd.date_range(days.min(), days.max(), freq="D"))
    offday = daily.index.map(cal["is_offday"]).to_numpy().astype(bool)
    daily[offday] = np.nan  # bayramlar seviyeyi aşağı çekmesin
    level = daily.rolling(14, min_periods=3).mean().shift(2)  # D+1 -> D-1'de biten pencere
    df["level"] = days.map(level).to_numpy()
    df["lag_48_ratio"] = df["lag_48"] / df["level"]
    df["lag_168_ratio"] = df["lag_168"] / df["level"]
    df["lag_336_ratio"] = df["y"].shift(336) / df["level"]
    return df


def day_calendar(hol: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Günlük takvim: bayram bayrakları, köprü günleri, bayrama uzaklık.

    KÖPRÜ GÜNÜ KURALI
    Keşif analizinde bayramın yanındaki bazı iş günlerinde tüketimin %11–18
    düştüğünü gördük: hükümetin ilan ettiği idari izinler ve insanların aldığı
    yıllık izinler. Resmi idari izin listesini tutmak yerine önceden bilinen
    bir kural kullanıyoruz:
        İki tatil arasında sıkışmış en çok 2 iş gününden oluşan bir grup,
        tatillerden biri dini bayram ya da arifesiyse köprüdür.
    (Tatil = hafta sonu, bayram ya da arife.) Örnek: 2024'te arife Salı, bayram
    Çarşamba–Cuma; aradaki Pazartesi köprü.

    İlk denemede kural daha genişti (3 iş günü; milli bayramların yanındaki tek
    günler de dahil). Veride bu günlerin çoğunda tüketim düşmüyordu, kuralı
    daralttık. Kalan sınırda vakaları bayrama uzaklık özellikleri karşılıyor.
    """
    idx = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame(index=idx)
    kind = idx.map(hol["kind"])
    religious = pd.Series(idx.map(hol["religious"]), index=idx).eq(True)
    cal["is_religious_holiday"] = ((kind == "holiday") & religious).astype(int)
    cal["is_national_holiday"] = ((kind == "holiday") & ~religious).astype(int)
    cal["is_half_day"] = (kind == "half_day").astype(int)

    non_work = (idx.day_of_week >= 5) | pd.notna(kind)
    religious_off = religious.to_numpy()  # dini bayram ya da arifesi
    is_bridge = np.zeros(len(idx), dtype=int)
    i = 0
    while i < len(idx):
        if non_work[i]:
            i += 1
            continue
        j = i
        while j < len(idx) and not non_work[j]:
            j += 1  # [i, j) ardışık iş günleri
        bounded = i > 0 and j < len(idx)
        if bounded:
            run = j - i
            near_religious = religious_off[i - 1] or religious_off[j]
            if run <= 2 and near_religious:
                is_bridge[i:j] = 1
        i = j
    cal["is_bridge"] = is_bridge
    cal["is_offday"] = (cal[["is_religious_holiday", "is_national_holiday", "is_half_day", "is_bridge"]].sum(axis=1) > 0).astype(int)

    # Bayrama uzaklık (gün). Bayramdan önceki günlerde tüketim düşmeye başlar
    # (yola çıkanlar), sonrasında da hemen toparlanmaz.
    rel_days = hol.index[hol["religious"]].sort_values()
    pos = rel_days.searchsorted(idx)
    nxt = np.array([(rel_days[p] - d).days if p < len(rel_days) else 99 for p, d in zip(pos, idx)])
    prv_pos = rel_days.searchsorted(idx, side="right") - 1
    prv = np.array([(d - rel_days[p]).days if p >= 0 else 99 for p, d in zip(prv_pos, idx)])
    cal["days_to_religious"] = np.clip(nxt, 0, 30)
    cal["days_since_religious"] = np.clip(prv, 0, 30)
    return cal
