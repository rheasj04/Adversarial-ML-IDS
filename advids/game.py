"""Game-theoretic layer: the attacker/defender interaction as a normal-form
game over *empirically measured* payoffs.

Rows = attacker pure strategies (attack method x target surrogate),
columns = defender pure strategies (detector configurations).

* ``solve_zero_sum``     - minimax / Nash equilibrium by linear programming
                            (von Neumann). The defender's mixed strategy is a
                            randomised deployment (moving-target defence).
* ``fictitious_play``    - Brown/Robinson learning dynamics; converges to the
                            zero-sum value, used as an independent check.
* ``strong_stackelberg`` - defender commits first (it deploys, the attacker
                            probes), attacker best-responds; general-sum because
                            attack costs and false-alarm costs differ. Solved by
                            the multiple-LPs method (Conitzer & Sandholm, 2006).
* ``double_oracle``      - McMahan et al. (2003): grow both strategy sets with
                            best responses until neither side can improve. Lets
                            the game escape a hand-picked, finite strategy list.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import linprog


@dataclass
class ZeroSumSolution:
    value: float           # defender's minimax expected loss
    defender: np.ndarray   # mixed strategy over columns
    attacker: np.ndarray   # mixed strategy over rows


def solve_zero_sum(L: np.ndarray) -> ZeroSumSolution:
    """``L[a, d]`` = defender loss (= attacker gain). Defender minimises the
    worst-case expected loss; attacker maximises. Returns both equilibrium
    strategies (LP and its dual)."""
    L = np.asarray(L, float)
    m, n = L.shape
    # defender: min v  s.t.  L q <= v,  sum q = 1,  q >= 0     vars: [q (n), v]
    c = np.r_[np.zeros(n), 1.0]
    res_d = linprog(c, A_ub=np.c_[L, -np.ones(m)], b_ub=np.zeros(m),
                    A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                    bounds=[(0, None)] * n + [(None, None)], method="highs")
    # attacker: max u  s.t.  p^T L >= u,  sum p = 1,  p >= 0   vars: [p (m), u]
    c = np.r_[np.zeros(m), -1.0]
    res_a = linprog(c, A_ub=np.c_[-L.T, np.ones(n)], b_ub=np.zeros(n),
                    A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0],
                    bounds=[(0, None)] * m + [(None, None)], method="highs")
    assert res_d.success and res_a.success, (res_d.message, res_a.message)
    q = np.clip(res_d.x[:n], 0, None)
    p = np.clip(res_a.x[:m], 0, None)
    return ZeroSumSolution(value=float(res_d.x[-1]), defender=q / q.sum(), attacker=p / p.sum())


def fictitious_play(L: np.ndarray, iters: int = 20000) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Both players best-respond to the opponent's empirical frequency.
    Returns empirical mixtures and the per-iteration duality gap."""
    L = np.asarray(L, float)
    m, n = L.shape
    ca, cd = np.zeros(m), np.zeros(n)
    ca[0] = cd[0] = 1
    gaps = []
    for t in range(1, iters + 1):
        p, q = ca / ca.sum(), cd / cd.sum()
        ca[np.argmax(L @ q)] += 1      # attacker maximises loss
        cd[np.argmin(p @ L)] += 1      # defender minimises loss
        if t % 50 == 0 or t == iters:
            gaps.append(float(np.max(L @ q) - np.min(p @ L)))
    return ca / ca.sum(), cd / cd.sum(), gaps


@dataclass
class StackelbergSolution:
    defender: np.ndarray
    attacker_response: int
    defender_utility: float
    attacker_utility: float


def strong_stackelberg(Ud: np.ndarray, Ua: np.ndarray) -> StackelbergSolution:
    """Leader = defender (columns), follower = attacker (rows).
    ``Ud[a, d]``, ``Ua[a, d]``: utilities (higher is better for each).

    For every attacker pure response a*, solve
        max_q  q . Ud[a*]   s.t.  q . Ua[a*] >= q . Ua[a']  for all a',  q in simplex
    and keep the best feasible one (ties broken in the leader's favour = strong SSE).
    """
    Ud, Ua = np.asarray(Ud, float), np.asarray(Ua, float)
    m, n = Ud.shape
    best = None
    for a in range(m):
        A_ub = Ua - Ua[a]          # (q . Ua[a'] - q . Ua[a]) <= 0
        res = linprog(-Ud[a], A_ub=A_ub, b_ub=np.zeros(m), A_eq=np.ones((1, n)), b_eq=[1.0],
                      bounds=[(0, None)] * n, method="highs")
        if res.success and (best is None or -res.fun > best[0] + 1e-12):
            q = np.clip(res.x, 0, None)
            best = (-res.fun, a, q / q.sum())
    val, a, q = best
    return StackelbergSolution(defender=q, attacker_response=a, defender_utility=float(val),
                               attacker_utility=float(q @ Ua[a]))


@dataclass
class DoubleOracleLog:
    values: list[float] = field(default_factory=list)          # restricted-game value
    attacker_br: list[float] = field(default_factory=list)     # attacker BR loss vs q (upper bound)
    defender_br: list[float] = field(default_factory=list)     # defender BR loss vs p (lower bound)
    defender_mix: list[np.ndarray] = field(default_factory=list)
    attacker_mix: list[np.ndarray] = field(default_factory=list)


def double_oracle(payoff: Callable[[int, int], float],
                  attacker_oracle: Callable[[np.ndarray], int],
                  defender_oracle: Callable[[np.ndarray], int],
                  n_att: int, n_def: int, max_iters: int = 5, tol: float = 0.005,
                  min_iters: int = 1, verbose: bool = True) -> tuple[ZeroSumSolution, DoubleOracleLog, np.ndarray]:
    """Generic double oracle for a zero-sum game with loss ``payoff(a, d)``.

    ``attacker_oracle(q)`` builds a best-responding attack against the defender
    mixture ``q`` and returns its new row index; ``defender_oracle(p)`` builds a
    best-responding defender against attacker mixture ``p`` and returns its new
    column index. Both may append to state captured in ``payoff``.
    """
    log = DoubleOracleLog()
    L = np.array([[payoff(a, d) for d in range(n_def)] for a in range(n_att)], float)
    for it in range(max_iters):
        sol = solve_zero_sum(L)
        log.values.append(sol.value)
        log.defender_mix.append(sol.defender)
        log.attacker_mix.append(sol.attacker)
        a_new = attacker_oracle(sol.defender)
        d_new = defender_oracle(sol.attacker)
        # grow the matrix with the new row and column
        n_att, n_def = max(n_att, a_new + 1), max(n_def, d_new + 1)
        L = np.array([[L[a, d] if a < L.shape[0] and d < L.shape[1] else payoff(a, d)
                       for d in range(n_def)] for a in range(n_att)])
        ub = float(L[a_new, : len(sol.defender)] @ sol.defender)
        lb = float(sol.attacker @ L[: len(sol.attacker), d_new])
        log.attacker_br.append(ub)
        log.defender_br.append(lb)
        if verbose:
            print(f"[DO] iter {it}: restricted value={sol.value:.4f}  "
                  f"attacker-BR={ub:.4f}  defender-BR={lb:.4f}  gap={ub - lb:.4f}")
        # with approximate oracles lb may exceed the value (no improving
        # defender found); stop when neither oracle improves by more than tol
        if it + 1 >= min_iters and ub - sol.value < tol and sol.value - lb < tol:
            break
    sol = solve_zero_sum(L)
    log.values.append(sol.value)
    log.defender_mix.append(sol.defender)
    log.attacker_mix.append(sol.attacker)
    return sol, log, L
