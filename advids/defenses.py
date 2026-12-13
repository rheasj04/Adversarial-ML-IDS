"""Defender configurations. Each one is a complete alerting system exposing
``predict(X) -> {0 benign, 1 alert}``; these are the defender's pure
strategies in the game.

In an IDS, *detecting* an adversarial input is as good as classifying it as
malicious, so detector-style defences (feature squeezing, autoencoder) raise an
alert by OR-ing with the base classifier. Their thresholds are calibrated on
benign validation traffic to a fixed extra false-positive budget.
"""
from __future__ import annotations

import numpy as np
import torch

from .models import Autoencoder, margin


class Single:
    def __init__(self, model):
        self.model, self.name = model, model.name

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X):
        return self.model.predict_proba(X)


def squeeze_np(X: np.ndarray, n_num: int, bits: int) -> np.ndarray:
    X = X.copy()
    levels = 2 ** bits - 1
    X[:, :n_num] = np.round(X[:, :n_num] * levels) / levels
    return X


def squeeze_ste(x: torch.Tensor, n_num: int, bits: int) -> torch.Tensor:
    """Bit-depth squeeze with a straight-through gradient (BPDA) for adaptive attacks."""
    levels = 2 ** bits - 1
    num = x[:, :n_num]
    sq = num + (torch.round(num * levels) / levels - num).detach()
    return torch.cat([sq, x[:, n_num:]], 1)


class FeatureSqueezing:
    """Xu et al. (NDSS 2018): flag inputs whose prediction moves a lot when the
    feature bit-depth is reduced."""

    def __init__(self, mlp, n_num: int, bits: int = 4, name: str | None = None):
        self.mlp, self.n_num, self.bits = mlp, n_num, bits
        self.name = name or f"Squeeze({mlp.name})"

    def _gap(self, X):
        return np.abs(self.mlp.predict_proba(X) - self.mlp.predict_proba(squeeze_np(X, self.n_num, self.bits)))

    def calibrate(self, X_benign, fpr_budget=0.01):
        self.tau = float(np.quantile(self._gap(X_benign), 1 - fpr_budget))
        return self

    def predict(self, X):
        return ((self.mlp.predict(X) == 1) | (self._gap(X) > self.tau)).astype(int)

    def score(self, X):
        # smooth score for black-box queries: > 0.5 iff an alert is raised
        return np.maximum(self.mlp.predict_proba(X), 0.5 * self._gap(X) / max(self.tau, 1e-9))

    def adaptive_objective(self):
        f = self.mlp.logits
        return lambda x: margin(f(x)) + margin(f(squeeze_ste(x, self.n_num, self.bits)))


class AEGuard:
    """Classifier OR autoencoder anomaly alarm (benign-manifold check)."""

    def __init__(self, clf, ae: Autoencoder, name: str | None = None):
        self.clf, self.ae = clf, ae
        self.name = name or f"AE+{clf.name}"

    def calibrate(self, X_benign, fpr_budget=0.01):
        self.tau = float(np.quantile(self.ae.score(X_benign), 1 - fpr_budget))
        return self

    def predict(self, X):
        return ((self.clf.predict(X) == 1) | (self.ae.score(X) > self.tau)).astype(int)

    def score(self, X):
        # smooth score for black-box queries: > 0.5 iff an alert is raised
        return np.maximum(self.clf.predict_proba(X), 0.5 * self.ae.score(X) / self.tau)

    def adaptive_objective(self, lam: float = 5.0):
        f, tau = self.clf.logits, self.tau
        return lambda x: margin(f(x)) + lam * torch.relu(self.ae.score_torch(x) - 0.8 * tau) / tau


class Ensemble:
    """Majority vote over heterogeneous models (Tramer et al. 2018 style
    diversity: gradient-based and tree models transfer poorly to each other)."""

    def __init__(self, models, name: str | None = None):
        self.models = models
        self.name = name or "Vote(" + ",".join(m.name for m in models) + ")"

    def predict(self, X):
        votes = np.mean([m.predict(X) for m in self.models], axis=0)
        return (votes > 0.5).astype(int)

    def score(self, X):
        # soft score for black-box queries: vote fraction (decides the label;
        # < 0.5 iff benign) plus a small mean-probability term as tie-breaker.
        votes = np.mean([m.predict(X) for m in self.models], axis=0)
        prob = np.mean([m.predict_proba(X) for m in self.models], axis=0)
        return votes + 0.1 * (prob - 0.5)
