"""5. hafta: küçük bir sinir ağı (MLP, çok katmanlı algılayıcı) ile tahmin.

Adil bir karşılaştırma için LightGBM'le aynı özellikleri ve aynı hedefi
(y / level oranı) kullanıyoruz; tek fark model.

Sinir ağı ile ağaç modeli arasındaki pratik farklar:
- Ölçek: Ağaçlar "sıcaklık 25'ten büyük mü?" diye böler, sayıların büyüklüğü
  önemsizdir. Sinir ağı ise sayıları çarpıp toplar; sıcaklık (~20) ile
  oran (~1) aynı ölçekte olmazsa eğitim dengesizleşir. Bu yüzden sayısal
  özellikleri standartlaştırıyoruz: (x - ortalama) / standart sapma,
  ortalama ve sapma YALNIZCA eğitim verisinden.
- Kategoriler: "saat" 0–23 sayısı olarak verilirse ağ "23, 22'ye yakın,
  0'a uzak" sanar. Saat, gün ve ay one-hot kodlanıyor.
- Boş değerler: LightGBM boş değerle çalışabilir, sinir ağı çalışamaz;
  boş özellikli satırlar eğitimde atlanıyor, tahminde NaN kalıyor.
- Rastgelelik: Başlangıç ağırlıkları rastgele; aynı ağı iki kez eğitmek
  farklı sonuç verir. Birkaç tohumla (seed) eğitip ortalamasını alıyoruz.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .gbm import FEATURES

CATEGORICAL = {"hour": 24, "dow": 7, "month": 12}
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


class _MLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple[int, ...], dropout: float):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            # Dropout: eğitimde nöronların rastgele bir kısmını kapatır; ağın
            # tek bir özelliğe aşırı güvenmesini (ezber) engeller.
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPForecaster:
    def __init__(self, hidden=(128, 64), dropout=0.1, lr=1e-3, batch_size=512,
                 max_epochs=200, patience=15, seeds=(0, 1, 2)):
        self.hidden, self.dropout, self.lr = hidden, dropout, lr
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.seeds = seeds
        self.models: list[_MLP] = []
        self.best_epochs: list[int] = []
        self.history: list[list[float]] = []

    # --- Hazırlık ---
    def _matrix(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Özellik matrisi ve 'bu satır kullanılabilir mi' maskesi."""
        ok = df[NUMERIC + ["level"]].notna().all(axis=1).to_numpy()
        num = (df[NUMERIC].to_numpy(dtype=float) - self.mean_) / self.std_
        onehots = [np.eye(n)[df[c].fillna(0).astype(int).to_numpy() - (1 if c == "month" else 0)]
                   for c, n in CATEGORICAL.items()]
        X = np.nan_to_num(np.hstack([num, *onehots])).astype(np.float32)
        return X, ok

    def _target(self, df):
        return ((df["y"] / df["level"]).to_numpy() - self.y_mean_) / self.y_std_

    def _fit_scaler(self, train: pd.DataFrame) -> None:
        self.mean_ = train[NUMERIC].mean().to_numpy()
        self.std_ = train[NUMERIC].std().replace(0, 1).to_numpy()
        r = train["y"] / train["level"]
        self.y_mean_, self.y_std_ = float(r.mean()), float(r.std())

    # --- Eğitim ---
    def _train_one(self, X, y, seed, epochs=None, Xv=None, yv=None, level_v=None, actual_v=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = _MLP(X.shape[1], self.hidden, self.dropout)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
        best, best_state, best_epoch, wait, hist = np.inf, None, 0, 0, []
        n_epochs = epochs or self.max_epochs
        for epoch in range(1, n_epochs + 1):
            model.train()
            perm = torch.randperm(len(Xt))  # her turda satırların sırası karıştırılır (yalnızca eğitim içinde)
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            if Xv is None:
                continue
            # Erken durdurma: doğrulama MAPE'si `patience` tur iyileşmezse dur, en iyi turdaki ağırlıklara dön.
            pred = self._decode(model, Xv) * level_v
            score = float(np.mean(np.abs(actual_v - pred) / actual_v) * 100)
            hist.append(score)
            if score < best - 1e-4:
                best, best_epoch, wait = score, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_epoch, hist

    def _decode(self, model, X) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            z = model(torch.from_numpy(X)).numpy()
        return z * self.y_std_ + self.y_mean_

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None,
            epochs: list[int] | None = None) -> "MLPForecaster":
        """valid verilirse erken durdurma; verilmezse `epochs` (tohum başına) kadar eğitir."""
        train = train.dropna(subset=["y", "level", "temp_fc"])
        self._fit_scaler(train)
        X, ok = self._matrix(train)
        y = self._target(train)
        X, y = X[ok], y[ok]
        args = {}
        if valid is not None:
            valid = valid.dropna(subset=["y", "level", "temp_fc"])
            Xv, okv = self._matrix(valid)
            args = {"Xv": Xv[okv], "level_v": valid["level"].to_numpy()[okv], "actual_v": valid["y"].to_numpy()[okv]}
        self.models, self.best_epochs, self.history = [], [], []
        for i, seed in enumerate(self.seeds):
            model, best_epoch, hist = self._train_one(
                X, y, seed, epochs=None if epochs is None else epochs[i], **args)
            self.models.append(model)
            self.best_epochs.append(best_epoch or (epochs[i] if epochs else self.max_epochs))
            self.history.append(hist)
        return self

    def predict(self, df: pd.DataFrame, per_seed: bool = False):
        X, ok = self._matrix(df)
        level = df["level"].to_numpy()
        preds = []
        for model in self.models:
            p = np.full(len(df), np.nan)
            p[ok] = self._decode(model, X[ok]) * level[ok]
            preds.append(pd.Series(p, index=df.index))
        if per_seed:
            return preds
        return pd.concat(preds, axis=1).mean(axis=1)  # tohumların ortalaması
