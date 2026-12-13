"""Detectors: a differentiable MLP (with optional constrained adversarial
training), tree ensembles, and a benign-only autoencoder."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from .data import Constraints


def _batches(n: int, bs: int, rng: np.random.Generator, shuffle: bool = True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i: i + bs]


class MLPNet(nn.Module):
    def __init__(self, d: int, hidden=(256, 128), dropout: float = 0.1):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def margin(logits: torch.Tensor) -> torch.Tensor:
    """Attack-vs-benign logit margin; the evader wants it < 0."""
    return logits[:, 1] - logits[:, 0]


class TorchMLP:
    """sklearn-like wrapper. ``adv_eps > 0`` turns on Madry-style PGD
    adversarial training where *only malicious rows* are perturbed, under the
    domain constraints (the attacker cannot touch benign traffic)."""

    differentiable = True

    def __init__(self, name="MLP", epochs=8, lr=1e-3, batch_size=512, adv_eps=0.0,
                 adv_steps=7, constraints: Constraints | None = None, seed=0):
        self.name, self.epochs, self.lr, self.bs = name, epochs, lr, batch_size
        self.adv_eps, self.adv_steps, self.constraints, self.seed = adv_eps, adv_steps, constraints, seed

    def fit(self, X, y, extra_adv: np.ndarray | None = None, init_from: "TorchMLP | None" = None):
        """``extra_adv``: optional pool of pre-computed adversarial malicious
        rows mixed into every epoch (used by the double-oracle defender).
        ``init_from``: warm-start from another TorchMLP's weights."""
        from .attacks import pgd_torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = MLPNet(X.shape[1])
        if init_from is not None:
            self.model.load_state_dict(init_from.model.state_dict())
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        lossf = nn.CrossEntropyLoss()
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
        if extra_adv is not None and len(extra_adv):
            Xt = torch.cat([Xt, torch.from_numpy(extra_adv)])
            yt = torch.cat([yt, torch.ones(len(extra_adv), dtype=torch.long)])
        for ep in range(self.epochs):
            self.model.train()
            tot = 0.0
            for b in _batches(len(Xt), self.bs, rng):
                xb, yb = Xt[b], yt[b]
                if self.adv_eps > 0:
                    mal = yb == 1
                    if mal.any():
                        self.model.eval()
                        x_adv = pgd_torch(lambda z: margin(self.model(z)), xb[mal], self.constraints,
                                          eps=self.adv_eps, steps=self.adv_steps, random_start=True)
                        self.model.train()
                        xb = torch.cat([xb, x_adv])
                        yb = torch.cat([yb, torch.ones(len(x_adv), dtype=torch.long)])
                opt.zero_grad()
                loss = lossf(self.model(xb), yb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            print(f"  [{self.name}] epoch {ep + 1}/{self.epochs} loss={tot / len(Xt):.4f}")
        self.model.eval()
        return self

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict_proba(self, X) -> np.ndarray:
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 8192):
                out.append(torch.softmax(self.model(torch.from_numpy(X[i: i + 8192])), 1)[:, 1].numpy())
        return np.concatenate(out)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


class SkModel:
    differentiable = False

    def __init__(self, name, est):
        self.name, self.est = name, est

    def fit(self, X, y):
        print(f"  [{self.name}] fitting")
        self.est.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


def random_forest(seed=0):
    return SkModel("RF", RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed))


def gradient_boosting(seed=0):
    return SkModel("GBDT", HistGradientBoostingClassifier(max_iter=200, random_state=seed))


class AENet(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, d), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))


class Autoencoder:
    """Trained on benign traffic only; reconstruction error = anomaly score."""

    def __init__(self, epochs=15, lr=1e-3, batch_size=512, seed=0):
        self.epochs, self.lr, self.bs, self.seed = epochs, lr, batch_size, seed

    def fit(self, X_benign):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = AENet(X_benign.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        Xt = torch.from_numpy(X_benign)
        for ep in range(self.epochs):
            tot = 0.0
            for b in _batches(len(Xt), self.bs, rng):
                opt.zero_grad()
                loss = ((self.model(Xt[b]) - Xt[b]) ** 2).mean()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
        print(f"  [AE] final recon loss={tot / len(Xt):.5f}")
        self.model.eval()
        return self

    def score_torch(self, x: torch.Tensor) -> torch.Tensor:
        return ((self.model(x) - x) ** 2).mean(1)

    def score(self, X) -> np.ndarray:
        with torch.no_grad():
            return self.score_torch(torch.from_numpy(X)).numpy()
