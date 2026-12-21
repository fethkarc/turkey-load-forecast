"""Türkiye bayram takvimi: günlük tablo.

Neden ayrı modül: Bayramlar hem keşif analizinde (aykırı günleri açıklamak)
hem de 4. haftada modelin özelliklerinde kullanılacak. Tek yerde dursun.

Neden önemli: Ramazan ve Kurban Bayramı hicri takvime göre her yıl ~11 gün
öne kayar. Model "Nisan ortası" diye bir şey öğrenemez; ona "bugün bayram"
bilgisini ayrıca vermemiz gerekir. `holidays` kütüphanesi bu tarihleri
hesaplıyor, ayrıca arifeleri (yarım gün) de biliyor.

Bilmediği şey: Hükümetin bayramı 9 güne uzatmak için verdiği "idari izin"
köprü günleri. Bunları keşif analizinde veriden bulacağız.
"""
import holidays
import pandas as pd

RELIGIOUS = ("Ramazan Bayramı", "Kurban Bayramı")


def holiday_table(start_year: int, end_year: int) -> pd.DataFrame:
    """Her bayram ve arife günü için bir satır.

    Sütunlar: name, kind ('holiday' | 'half_day'), religious (bool).
    İndeks: tarih (datetime64, saatsiz).
    """
    years = range(start_year, end_year + 1)
    rows = []
    for kind, category in (("holiday", "public"), ("half_day", "half_day")):
        # language="tr" şart (8. hafta, CI'da yakalandı): Dil verilmezse kütüphane
        # adları bilgisayarın dil ayarına göre veriyor. GitHub'ın İngilizce
        # sunucusunda "Ramazan Bayramı" yerine İngilizce ad geliyor ve dini
        # bayramlar tanınmıyordu.
        for day, name in holidays.country_holidays("TR", years=years, categories=category,
                                                   language="tr").items():
            rows.append({
                "date": pd.Timestamp(day),
                "name": name,
                "kind": kind,
                "religious": any(r in name for r in RELIGIOUS),
            })
    df = pd.DataFrame(rows).sort_values("date")
    # Aynı gün hem tam hem yarım gün görünürse tam gün kazanır.
    df = df.drop_duplicates("date", keep="first").set_index("date")
    return df
