"""Blog yazısındaki dört grafiğin İngilizce sürümleri.

Not defterlerindeki (01_kesif_analizi, 05_degerlendirme) hücrelerin aynısı; yalnızca etiketler İngilizce.
Neden ayrı betik: not defterlerini yeniden çalıştırmak backtest dahil uzun sürüyor; burada yalnızca
kaydedilmiş veriden (hourly.parquet, backtest parquet) çizim yapılıyor.

Kullanım:  python notebooks/figures_en.py <çıktı klasörü>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from load_forecast.config import PROCESSED_DIR
from load_forecast.backtest import BACKTEST_PATH
from load_forecast.holidays_tr import holiday_table

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/figures/en")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (11, 4.2), "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "timezone": "Europe/Istanbul",
})
GW = 1000
COLORS = {"lgbm": "#c0392b", "epias": "#e08a2c", "y": "#1f4e79"}
# İngilizce tarih biçimi: gün ve kısa ay adı (Türkçe grafiklerde "07.12" idi).
DAY_FMT = mdates.DateFormatter("%d %b")
QUARTER_FMT = mdates.DateFormatter("%b %Y")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


hourly = pd.read_parquet(PROCESSED_DIR / "hourly.parquet")
bt = pd.read_parquet(BACKTEST_PATH)

# ---------- 05: sıcaklık ve tüketim (01_kesif_analizi, hücre 15) ----------
h = hourly.loc[: hourly["consumption"].last_valid_index()].copy()
h["temp"] = h[["temp_istanbul", "temp_ankara", "temp_izmir"]].mean(axis=1)
holidays = holiday_table(h.index.year.min(), h.index.year.max())
daily = h.resample("D").mean()
daily.index = daily.index.tz_localize(None)
daily = daily.join(holidays)
daily["dow"] = daily.index.day_of_week

wd = daily[(daily["dow"] < 5) & daily["name"].isna()].dropna(subset=["temp"])
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(wd["temp"], wd["consumption"] / GW, c=wd.index.year, s=9, cmap="viridis", alpha=0.7)
coef = np.polyfit(wd["temp"], wd["consumption"], 2)
xs = np.linspace(wd["temp"].min(), wd["temp"].max(), 200)
ax.plot(xs, np.polyval(coef, xs) / GW, color="#c0392b", lw=2.5, label="Quadratic fit")
ax.axvline(-coef[1] / (2 * coef[0]), color="#c0392b", ls="--", lw=1)
ax.set(title="Daily mean temperature and demand (weekdays, holidays excluded)",
       xlabel="Mean temperature of three cities (°C)", ylabel="GW")
fig.colorbar(sc, ax=ax, label="Year")
ax.legend()
save(fig, "05_sicaklik_u")

# ---------- ortak: backtest hataları (05_degerlendirme, hücre 1) ----------
models = ["naive", "linear", "lgbm_v1", "lgbm_recent", "lgbm", "mlp", "ensemble_v1", "ensemble", "epias"]
mask = bt[models + ["y"]].notna().all(axis=1)
ape = {m: ((bt["y"] - bt[m]).abs() / bt["y"] * 100)[mask] for m in models}
temp_act = hourly[[f"temp_{c}" for c in ("istanbul", "ankara", "izmir")]].mean(axis=1).resample("D").mean()

# ---------- 23: Aralık 2026 soğuk dalgası (hücre 9) ----------
w = bt.loc["2026-11-23":"2026-12-13"]
fig, ax1 = plt.subplots()
ax1.plot(w.index, w["y"] / GW, color=COLORS["y"], lw=2, label="Actual")
ax1.plot(w.index, w["ensemble_v1"] / GW, color="#7d3c98", lw=1.2, label="My forecast (average)")
ax1.plot(w.index, w["epias"] / GW, color=COLORS["epias"], lw=1.2, label="EPİAŞ official")
ax1.set_ylabel("GW")
ax2 = ax1.twinx()
t = temp_act.loc["2026-11-23":"2026-12-13"]
ax2.plot(t.index + pd.Timedelta(hours=12), t, color="#5dade2", ls="--", marker="o", ms=3, label="Daily mean temperature")
ax2.set_ylabel("°C", color="#5dade2")
ax2.grid(False)
ax1.set_title("December 2026 cold snap: demand climbs fast, the model lags behind")
ax1.xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax1.xaxis.set_major_formatter(DAY_FMT)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
save(fig, "23_aralik_2026_soguk")

# ---------- 24: kış tüketiminin soğuğa duyarlılığı (hücre 11) ----------
d = pd.DataFrame({"y": hourly["consumption"].resample("D").mean(), "t": temp_act}).dropna()
d.index = d.index.tz_localize(None)
hol_all = holiday_table(2021, 2027)
d = d[(d.index.day_of_week < 5) & ~d.index.isin(hol_all.index)]
d = d[d.index.month.isin([11, 12, 1, 2])]
d["winter"] = np.where(d.index.month >= 11, d.index.year, d.index.year - 1)
sens = pd.Series({f"{s}–{s + 1}": round(-np.polyfit(g["t"], g["y"], 1)[0]) for s, g in d.groupby("winter")})
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(sens.index, sens.values, color=["#aab7b8"] * 3 + ["#2471a3"] * (len(sens) - 3))
ax.set(title="Sensitivity of winter demand to cold (Nov–Feb, regular weekdays)", ylabel="MW / °C")
save(fig, "24_soguk_duyarliligi")

# ---------- 26: test dönemi, çeyreklere göre hata (hücre 19) ----------
names = {"naive": "Naive (last week)", "linear": "Linear: + lags", "lgbm": "LightGBM + temperature change",
         "epias": "EPİAŞ official"}
q2 = pd.DataFrame({names[m]: ape[m].resample("QS").mean() for m in names})
fig, ax = plt.subplots(figsize=(10, 3.6))
for m, c in [("naive", "#aab7b8"), ("linear", "#7f8c8d"), ("lgbm", COLORS["lgbm"]), ("epias", COLORS["epias"])]:
    ax.plot(q2.index, q2[names[m]], marker="o", ms=5, label=names[m], color=c, lw=2.2 if m in ("lgbm", "epias") else 1.2)
ax.set(title="Test period: error by quarter (retrained monthly)", ylabel="MAPE (%)", ylim=(0, None))
ax.xaxis.set_major_formatter(QUARTER_FMT)
ax.legend(fontsize=8, ncol=2)
save(fig, "26_son_model_ceyrek")
