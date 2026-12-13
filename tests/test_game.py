import numpy as np

from advids import game


def test_rock_paper_scissors_uniform():
    L = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]], float)
    sol = game.solve_zero_sum(L)
    assert abs(sol.value) < 1e-8
    np.testing.assert_allclose(sol.defender, 1 / 3, atol=1e-6)
    np.testing.assert_allclose(sol.attacker, 1 / 3, atol=1e-6)


def test_dominated_strategy_gets_zero_weight():
    # column 1 is worse than column 0 against every attack
    L = np.array([[0.2, 0.5], [0.4, 0.9]])
    sol = game.solve_zero_sum(L)
    assert sol.defender[0] > 0.999 and abs(sol.value - 0.4) < 1e-8


def test_mixing_beats_every_pure_strategy():
    # each defence is blind to one attack: classic moving-target setting
    L = np.array([[0.9, 0.1], [0.1, 0.9]])
    sol = game.solve_zero_sum(L)
    assert abs(sol.value - 0.5) < 1e-8 and sol.value < L.max(0).min()


def test_fictitious_play_converges_to_lp_value():
    rng = np.random.default_rng(0)
    L = rng.random((5, 4))
    sol = game.solve_zero_sum(L)
    p, q, gaps = game.fictitious_play(L, iters=20000)
    assert gaps[-1] < 0.02
    assert abs(float(np.max(L @ q)) - sol.value) < 0.02


def test_stackelberg_commitment_advantage():
    # Conitzer & Sandholm style example: committing to a mix beats the pure Nash.
    # rows = follower actions, cols = leader actions
    Ud = np.array([[2.0, 4.0], [1.0, 3.0]])   # leader utility
    Ua = np.array([[1.0, 0.0], [0.0, 1.0]])   # follower utility
    sse = game.strong_stackelberg(Ud, Ua)
    # leader can mix up to 50/50 while keeping follower on row 0 -> utility 3
    assert abs(sse.defender_utility - 3.0) < 1e-6 and sse.attacker_response == 0


def test_stackelberg_equals_minimax_in_zero_sum():
    rng = np.random.default_rng(1)
    L = rng.random((4, 3))
    sse = game.strong_stackelberg(Ud=-L, Ua=L)
    assert abs(-sse.defender_utility - game.solve_zero_sum(L).value) < 1e-6


def test_double_oracle_recovers_full_game():
    rng = np.random.default_rng(2)
    L = rng.random((8, 8))
    full = game.solve_zero_sum(L)
    att, dfn = [0], [0]

    def payoff(a, d):
        return L[att[a], dfn[d]]

    def a_oracle(q):
        v = L[:, dfn] @ q
        att.append(int(np.argmax(v)))
        return len(att) - 1

    def d_oracle(p):
        v = p @ L[att[: len(p)], :]
        dfn.append(int(np.argmin(v)))
        return len(dfn) - 1

    sol, log, _ = game.double_oracle(payoff, a_oracle, d_oracle, 1, 1, max_iters=30, tol=1e-9, verbose=False)
    assert abs(sol.value - full.value) < 1e-6
