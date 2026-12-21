"""7. hafta: Streamlit paneli.

    streamlit run streamlit_app.py

Veri nereden geliyor: Bilgisayarda data/ klasöründe dosyalar varsa onları
okur. Streamlit Community Cloud'da ise repodaki `data` dalından okur; GitHub
Actions o dalı her sabah günceller (bkz. .github/workflows/daily.yml).

Neden ayrı bir dal: Veri dosyaları her gün değişiyor. main dalına her gün
3 MB'lık ikili dosya eklemek repo geçmişini yılda ~1 GB büyütürdü. `data`
dalı her seferinde tek bir commit'le baştan yazılıyor.

Panel model çalıştırmıyor; yalnızca kaydedilmiş tahminleri okuyup gösteriyor.
"""
import io
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from load_forecast.config import BAD_EPIAS_FORECAST_DAYS, TZ  # noqa: E402

REPO = "fethkarc/turkey-load-forecast"
DATA_URL = f"https://raw.githubusercontent.com/{REPO}/data/"
FILES = {"hourly": "data/processed/hourly.parquet", "forecasts": "data/live/forecasts.parquet"}

# Renkler: dataviz varsayılan paletinin 1. ve 2. kategorik renkleri (renk körlüğü
# için doğrulanmış); gerçekleşen tüketim nötr koyu gri.
C_OURS, C_EPIAS = "#257de0", "#f47230"
NAMES = {"y": "Gerçekleşen", "ours": "Bizim tahmin", "epias": "EPİAŞ planı"}
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
         "Eylül", "Ekim", "Kasım", "Aralık"]

st.set_page_config(page_title="Türkiye Elektrik Tüketimi Tahmini", page_icon="⚡", layout="wide")
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
C_ACTUAL = "#efefef" if DARK else "#3d3d3d"  # gerçekleşen: arka plana göre en koyu/en açık metin rengi


@st.cache_data(ttl=1800, show_spinner="Veri yükleniyor…")
def load(name: str) -> pd.DataFrame:
    local = ROOT / FILES[name]
    if local.exists():
        return pd.read_parquet(local)
    resp = requests.get(DATA_URL + FILES[name], timeout=30)
    resp.raise_for_status()
    return pd.read_parquet(io.BytesIO(resp.content))


def build_table() -> pd.DataFrame:
    hourly, fc = load("hourly"), load("forecasts")
    df = pd.DataFrame({"y": hourly["consumption"], "epias": hourly["epias_forecast"]})
    df = df.join(fc[["lgbm", "source", "issued_at"]].rename(columns={"lgbm": "ours"}), how="outer")
    bad = df.index.tz_convert(TZ).normalize().isin(pd.DatetimeIndex(BAD_EPIAS_FORECAST_DAYS).tz_localize(TZ))
    df.loc[bad, "epias"] = float("nan")  # bozuk günler karşılaştırmadan çıkarılır (bkz. README)
    return df


def ape(df: pd.DataFrame) -> pd.DataFrame:
    """Saatlik yüzde mutlak hata; yalnızca iki tahminin ve gerçeğin olduğu saatler."""
    d = df.dropna(subset=["y", "ours", "epias"])
    return pd.DataFrame({k: (d["y"] - d[k]).abs() / d["y"] * 100 for k in ("ours", "epias")})


def naive(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_convert(TZ).tz_localize(None)  # grafikte Türkiye saati


def fmt(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def layout(fig: go.Figure, height: int, ytitle: str) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


df = build_table()
errors = ape(df)
live = df[df["source"].eq("live")]
next_day = df["ours"].last_valid_index().tz_convert(TZ).normalize()
tomorrow = df.loc[next_day: next_day + pd.Timedelta(hours=23)]
last_actual = df["y"].last_valid_index()

# ---------------------------------------------------------------- başlık
st.title("⚡ Türkiye elektrik tüketimi: gün öncesi tahmin")
st.markdown(
    "Türkiye'nin saatlik elektrik tüketimini **bir gün önceden** tahmin eden bir LightGBM modeli. "
    "Her sabah 10:00'da yalnızca o anda bilinen verilerle ertesi günü tahmin ediyor ve "
    "[EPİAŞ](https://seffaflik.epias.com.tr)'ın yayımladığı resmi yük tahmin planıyla karşılaştırıyor."
)
issued = tomorrow["issued_at"].dropna()
st.caption(
    f"Son tahmin: {next_day:%d.%m.%Y} günü için"
    + (f", {issued.iloc[0]:%d.%m.%Y %H:%M}'de yapıldı" if len(issued) else "")
    + f" · Gerçekleşen tüketim {last_actual:%d.%m.%Y %H:%M}'e kadar"
)

# ---------------------------------------------------------------- özet sayılar
day_name = f"{next_day.day} {AYLAR[next_day.month - 1]} {GUNLER[next_day.dayofweek]}"
peak = tomorrow["ours"].max()
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{day_name} · tahmini tepe", f"{fmt(peak / 1000)} GW",
          help=f"Saat {tomorrow['ours'].idxmax():%H:%M}. Günlük ortalama {fmt(tomorrow['ours'].mean() / 1000)} GW.")
if tomorrow["epias"].notna().any():
    c2.metric("EPİAŞ planı · tepe", f"{fmt(tomorrow['epias'].max() / 1000)} GW",
              delta=f"bizim tahmin %{fmt(abs(peak / tomorrow['epias'].max() - 1) * 100)} "
                    f"{'düşük' if peak < tomorrow['epias'].max() else 'yüksek'}", delta_color="off", delta_arrow="off")
else:
    c2.metric("EPİAŞ planı · tepe", "henüz yok")
recent = errors.loc[errors.index >= errors.index.max() - pd.Timedelta(days=30)]
c3.metric("Son 30 gün · hata", f"%{fmt(recent['ours'].mean(), 2)}",
          delta=f"EPİAŞ %{fmt(recent['epias'].mean(), 2)}", delta_color="off", delta_arrow="off",
          help="MAPE: saatlik yüzde mutlak hatanın ortalaması. Düşük olan daha iyi.")
test = errors.loc[df.loc[errors.index, "source"].eq("backtest")]
c4.metric("2025–2026 testi · hata", f"%{fmt(test['ours'].mean(), 2)}",
          delta=f"EPİAŞ %{fmt(test['epias'].mean(), 2)}", delta_color="off", delta_arrow="off",
          help="Her ay yeniden eğitilen modelin 2025 başından bu yana geriye dönük testi.")

# ---------------------------------------------------------------- son 7 gün + yarın
st.subheader("Son bir hafta ve yarın")
win = df.loc[next_day - pd.Timedelta(days=7): next_day + pd.Timedelta(hours=23)]
fig = go.Figure()
fig.add_vrect(x0=naive(pd.DatetimeIndex([next_day]))[0], x1=naive(pd.DatetimeIndex([next_day + pd.Timedelta(hours=23)]))[0],
              fillcolor="rgba(37,125,224,0.07)", line_width=0, annotation_text="yarın", annotation_position="top left")
for col, color, width, dash in [("epias", C_EPIAS, 2, None), ("ours", C_OURS, 2, None), ("y", C_ACTUAL, 2.5, None)]:
    fig.add_scatter(x=naive(win.index), y=win[col] / 1000, name=NAMES[col], line=dict(color=color, width=width, dash=dash),
                    hovertemplate="%{y:.1f} GW")
fig.update_xaxes(tickformat="%d.%m\n%H:%M")
st.plotly_chart(layout(fig, 380, "GW"), use_container_width=True)

# ---------------------------------------------------------------- günlük hata
st.subheader("Son 30 günün günlük hatası")
daily = recent.groupby(recent.index.tz_convert(TZ).normalize()).mean()
fig = go.Figure()
for col, color in [("ours", C_OURS), ("epias", C_EPIAS)]:
    fig.add_bar(x=naive(daily.index), y=daily[col], name=NAMES[col], marker_color=color,
                hovertemplate="%{y:.2f}%")
fig.update_layout(bargap=0.25, bargroupgap=0.08)
fig.update_xaxes(tickformat="%d.%m")
st.plotly_chart(layout(fig, 300, "MAPE (%)"), use_container_width=True)
wins = (daily["ours"] < daily["epias"]).sum()
st.caption(f"Son {len(daily)} günün {wins} gününde bizim tahmin EPİAŞ planından daha isabetli.")

# ---------------------------------------------------------------- aylık hata
st.subheader("Aylara göre hata, 2025'ten bu yana")
monthly = errors.groupby(errors.index.tz_convert(TZ).tz_localize(None).to_period("M")).mean()
fig = go.Figure()
for col, color in [("ours", C_OURS), ("epias", C_EPIAS)]:
    fig.add_scatter(x=monthly.index.to_timestamp(), y=monthly[col], name=NAMES[col], mode="lines+markers",
                    line=dict(color=color, width=2), marker=dict(size=8), hovertemplate="%{y:.2f}%")
if len(live):
    start = naive(pd.DatetimeIndex([live.index.min()]))[0]
    fig.add_vline(x=start, line_dash="dot", line_color="gray")
    fig.add_annotation(x=start, y=1, yref="paper", text="canlı tahmin başladı ", showarrow=False, xanchor="right")
x_end = max(monthly.index.to_timestamp()[-1], naive(pd.DatetimeIndex([next_day]))[0]) + pd.Timedelta(days=20)
fig.update_xaxes(tickformat="%m.%Y", range=[monthly.index.to_timestamp()[0] - pd.Timedelta(days=20), x_end])
fig.update_yaxes(rangemode="tozero")
st.plotly_chart(layout(fig, 320, "MAPE (%)"), use_container_width=True)
st.caption(
    "Canlı tahminden önceki aylar geriye dönük test: model her ay, o aya kadarki veriyle yeniden eğitilip "
    "o ay tahmin ettirildi. Canlı dönemde her tahmin, gerçekleşen tüketim bilinmeden önce kaydediliyor ve "
    "sonradan değiştirilmiyor."
)

# ---------------------------------------------------------------- tablo ve yöntem
with st.expander("Tablo görünümü: aylık hata"):
    table = monthly.rename(columns=NAMES).round(2)
    table.index = [f"{AYLAR[p.month - 1]} {p.year}" for p in table.index]
    st.dataframe(table, use_container_width=True)

with st.expander("Nasıl çalışıyor?"):
    st.markdown(f"""
**Veri.** EPİAŞ Şeffaflık Platformu'ndan saatlik gerçek zamanlı tüketim ve resmi yük tahmin planı;
Open-Meteo'dan İstanbul, Ankara ve İzmir için sıcaklık tahmini. 2021'den bugüne.

**Tahmin anı ve sızıntı.** Tahmin her gün 10:00'da ertesi gün için yapılıyor. Model yalnızca o anda
bilinenleri kullanıyor: 2 ve 7 gün önceki tüketim (dünkü tüketim henüz tam bilinmiyor), ertesi günün
hava *tahmini* (gerçekleşen sıcaklık değil), takvim ve bayramlar.

**Model.** LightGBM. Mutlak tüketim yerine "son iki haftanın seviyesine oranı" tahmin ediyor; bu, artan
tüketim eğilimine uyum sağlıyor. Hava değişimini yakalamak için geçen haftaya göre sıcaklık farkı da
özellik olarak var. Her gün tüm geçmişle yeniden eğitiliyor (~1 dakika).

**Bilinen zayıflıklar.** Dini bayramlar ve hemen sonrası, yılbaşı, ani soğuk dalgaları. Kış tüketiminin
soğuğa duyarlılığı 2023'ten beri yaklaşık iki katına çıktı; model bunu tam yakalayamıyor.

**Karşılaştırma notu.** EPİAŞ planının tam yayın saati ve hedeflediği tüketim tanımı doğrulanmadı;
karşılaştırma bu çekinceyle okunmalı.

Kod, analizler ve testler: [github.com/{REPO}](https://github.com/{REPO})
""")
