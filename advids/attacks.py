"""Constrained evasion attacks on malicious flows.

All attacks share one threat model: perturb only the mutable features of a
malicious record, within an L_inf budget ``eps`` (in scaled [0,1] units), with
increase-only features never decreasing. Outputs are passed through
``Preprocessor.repair`` by the caller so every adversarial record is a
realizable NSL-KDD record (integer counts, 0.01 rates).

* ``fgsm``          - one-step gradient sign (Goodfellow et al., 2015)
* ``pgd_torch``     - projected gradient descent on the logit margin
                       (Madry et al., 2018); accepts an extra differentiable
                       penalty for adaptive attacks (Tramer et al., 2020)
* ``random_search`` - score-based black-box attack for non-differentiable
                       detectors (Square-Attack-style; Andriushchenko et al., 2020)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .data import Constraints


def pgd_torch(objective: Callable[[torch.Tensor], torch.Tensor], x0: torch.Tensor,
              constraints: Constraints, eps: float, steps: int = 20, alpha: float | None = None,
              random_start: bool = True, repair: Callable | None = None) -> torch.Tensor:
    """Minimise ``objective(x)`` (per-sample, lower = more benign-looking).

    ``repair(X, X0)`` (numpy) maps an iterate onto realizable records; when
    given, the best iterate is chosen by the objective *after* repair, so the
    attacker optimises for what the detector will actually see.
    """
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    x0 = x0.detach()
    # track each sample's best iterate (starting from the clean point) so a
    # larger budget can never return a worse adversarial example
    best_x = x0.clone()
    with torch.no_grad():
        best_v = objective(x0)
    x = x0.clone()
    if random_start:
        x = constraints.project(x + torch.empty_like(x).uniform_(-eps, eps), x0, eps)
    for _ in range(steps + 1):
        x.requires_grad_(True)
        v = objective(x)
        (grad,) = torch.autograd.grad(v.sum(), x)
        with torch.no_grad():
            cand = x.detach()
            if repair is not None:
                cand = torch.from_numpy(repair(cand.numpy(), x0.numpy()))
                v = objective(cand)
            better = v < best_v
            best_x[better], best_v[better] = cand[better], v[better]
        x = constraints.project(x.detach() - alpha * grad.sign(), x0, eps)
    return best_x


def pgd(objective, X0: np.ndarray, constraints: Constraints, eps: float, steps: int = 20,
        batch_size: int = 2048, random_start: bool = True, repair: Callable | None = None) -> np.ndarray:
    out = []
    for i in range(0, len(X0), batch_size):
        xb = torch.from_numpy(X0[i: i + batch_size])
        out.append(pgd_torch(objective, xb, constraints, eps, steps, random_start=random_start,
                             repair=repair).numpy())
    return np.concatenate(out)


def fgsm(objective, X0: np.ndarray, constraints: Constraints, eps: float) -> np.ndarray:
    x0 = torch.from_numpy(X0)
    x = x0.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(objective(x).sum(), x)
    return constraints.project(x0 - eps * grad.sign(), x0, eps).numpy()


def random_search(score_fn: Callable[[np.ndarray], np.ndarray], X0: np.ndarray,
                  constraints: Constraints, eps: float, iters: int = 150, frac: float = 0.3,
                  seed: int = 0, repair: Callable | None = None) -> np.ndarray:
    """Black-box: propose ±eps vertex perturbations on a random subset of
    mutable coordinates, keep a proposal only if it lowers the detector's
    attack score. Stops early for samples already scored benign."""
    rng = np.random.default_rng(seed)
    mut_idx = np.where(constraints.mutable)[0]
    fix = (lambda X_, X0_: repair(X_, X0_)) if repair is not None else (lambda X_, X0_: X_)
    X = fix(constraints.project(X0 + eps * rng.choice([-1.0, 1.0], X0.shape).astype(np.float32), X0, eps), X0)
    best = score_fn(X)
    s0 = score_fn(X0)
    keep0 = s0 < best
    X[keep0], best[keep0] = X0[keep0], s0[keep0]
    for t in range(iters):
        active = best >= 0.5
        if not active.any():
            break
        idx = np.where(active)[0]
        Xa = X[idx].copy()
        k = max(1, int(frac * len(mut_idx) * (1 - t / iters)))  # shrink like Square Attack
        for row in range(len(idx)):
            cols = rng.choice(mut_idx, size=k, replace=False)
            Xa[row, cols] = X0[idx[row], cols] + eps * rng.choice([-1.0, 1.0], size=k)
        Xa = fix(constraints.project(Xa, X0[idx], eps), X0[idx])
        s = score_fn(Xa)
        better = s < best[idx]
        X[idx[better]], best[idx[better]] = Xa[better], s[better]
    return X.astype(np.float32)
