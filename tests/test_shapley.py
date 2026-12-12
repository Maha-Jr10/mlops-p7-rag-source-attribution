"""Shapley axioms and agreement between the methods, on games where the answer is known."""
import numpy as np
import pytest

from ragattr.attribution import exact_shapley, kernel_shap, leave_one_out, monte_carlo_shapley
from ragattr.game import TableGame

WEIGHTS = np.array([0.5, 0.2, 0.0, 0.3, 0.1])


def additive(S):
    return sum(WEIGHTS[i] for i in S)


def redundant(S):
    # Players 0 and 1 carry the same fact (worth 1). Player 2 adds 0.5 on its own.
    return (1.0 if (0 in S or 1 in S) else 0.0) + (0.5 if 2 in S else 0.0)


def test_exact_additive_game_returns_weights():
    g = TableGame(5, additive)
    assert np.allclose(exact_shapley(g.view(), 5), WEIGHTS)


def test_exact_efficiency_and_symmetry_on_redundant_game():
    g = TableGame(4, redundant)
    phi = exact_shapley(g.view(), 4)
    assert phi.sum() == pytest.approx(redundant({0, 1, 2, 3}) - redundant(set()))
    assert phi[0] == pytest.approx(0.5) and phi[1] == pytest.approx(0.5)  # credit is shared
    assert phi[3] == pytest.approx(0.0)                                     # null player


def test_loo_misses_redundant_passages():
    g = TableGame(4, redundant)
    phi = leave_one_out(g.view(), 4)
    assert phi[0] == pytest.approx(0.0) and phi[1] == pytest.approx(0.0)
    assert phi[2] == pytest.approx(0.5)


def test_exact_matches_brute_force_permutations():
    from itertools import permutations
    rng = np.random.default_rng(0)
    table = {frozenset(S): rng.random() for S in [()]}

    def f(S):
        key = frozenset(S)
        if key not in table:
            table[key] = rng.random()
        return table[key]

    n = 4
    g = TableGame(n, f)
    phi = exact_shapley(g.view(), n)
    brute = np.zeros(n)
    perms = list(permutations(range(n)))
    for order in perms:
        S = []
        for i in order:
            before = f(S)
            S.append(i)
            brute[i] += f(S) - before
    assert np.allclose(phi, brute / len(perms))


def test_monte_carlo_is_efficient_and_converges():
    g = TableGame(5, redundant)
    phi = monte_carlo_shapley(g.view(), 5, 400, np.random.default_rng(1))
    assert phi.sum() == pytest.approx(1.5)
    assert np.allclose(phi, exact_shapley(g.view(), 5), atol=0.06)


def test_kernel_shap_full_budget_is_exact():
    rng = np.random.default_rng(3)
    vals = {}

    def f(S):
        return vals.setdefault(frozenset(S), rng.random())

    g = TableGame(5, f)
    exact = exact_shapley(g.view(), 5)
    approx = kernel_shap(g.view(), 5, budget=2 ** 5, rng=np.random.default_rng(0))
    assert np.allclose(exact, approx, atol=1e-9)


def test_kernel_shap_respects_efficiency_with_small_budget():
    g = TableGame(6, redundant)
    phi = kernel_shap(g.view(), 6, budget=12, rng=np.random.default_rng(0))
    assert phi.sum() == pytest.approx(1.5)


def test_call_counting():
    g = TableGame(5, additive)
    v = g.view()
    exact_shapley(v, 5)
    assert v.calls == 32
    v2 = g.view()
    leave_one_out(v2, 5)
    assert v2.calls == 6


# ---- Methods from Nematov et al. (2025): TMC-Shapley, Beta Shapley, ContextCite

def test_tmc_without_truncation_equals_monte_carlo():
    from ragattr.attribution import tmc_shapley
    g = TableGame(5, redundant)
    a = tmc_shapley(g.view(), 5, 20, np.random.default_rng(4), tolerance=0.0)
    b = monte_carlo_shapley(g.view(), 5, 20, np.random.default_rng(4))
    assert np.allclose(a, b)


def test_tmc_truncation_saves_calls_and_keeps_redundant_credit():
    from ragattr.attribution import tmc_shapley
    g = TableGame(6, redundant)
    v_full, v_tmc = g.view(), g.view()
    monte_carlo_shapley(v_full, 6, 30, np.random.default_rng(2))
    phi = tmc_shapley(v_tmc, 6, 30, np.random.default_rng(2), tolerance=0.05)
    assert v_tmc.calls < v_full.calls
    assert phi[0] > 0.3 and phi[1] > 0.3 and abs(phi[3]) < 1e-9


def test_beta_one_one_is_shapley():
    from ragattr.attribution import beta_shapley_exact
    g = TableGame(5, redundant)
    assert np.allclose(beta_shapley_exact(g.view(), 5, alpha=1, beta=1), exact_shapley(g.view(), 5))


def test_beta_weights_favour_small_coalitions():
    from ragattr.attribution.beta_shapley import size_weights
    w = size_weights(8, 16, 1)
    assert w.sum() == pytest.approx(1.0) and w[0] > w[-1] and np.all(np.diff(w) < 0)


def test_beta_sampled_close_to_exact():
    from ragattr.attribution import beta_shapley, beta_shapley_exact
    g = TableGame(5, redundant)
    exact = beta_shapley_exact(g.view(), 5)
    approx = beta_shapley(g.view(), 5, 400, np.random.default_rng(0))
    assert np.allclose(exact, approx, atol=0.05)


def test_context_cite_recovers_additive_weights():
    from ragattr.attribution import context_cite
    g = TableGame(5, additive)
    phi = context_cite(g.view(), 5, 32, np.random.default_rng(0), lam=1e-6)
    assert np.allclose(phi, WEIGHTS, atol=1e-3)


# ---- Interaction index (synergy vs redundancy) and the correctness utility

def test_interaction_detects_synergy_and_redundancy():
    from ragattr.attribution import interaction_matrix

    def synergy(S):           # players 0 and 1 are only worth something together
        return 1.0 if (0 in S and 1 in S) else 0.0

    inter = interaction_matrix(TableGame(4, synergy).view(), 4)
    assert inter[0, 1] == pytest.approx(1.0) and abs(inter[0, 2]) < 1e-12
    phi = exact_shapley(TableGame(4, synergy).view(), 4)
    assert phi[0] == pytest.approx(0.5) and phi[1] == pytest.approx(0.5)   # a fair split
    J = interaction_matrix(TableGame(4, redundant).view(), 4)
    assert J[0, 1] < 0                                                    # same fact twice


def test_key_match_utility():
    from ragattr.corpus import Passage
    from ragattr.embed import HashEmbedder
    from ragattr.game import AnswerGame
    from ragattr.generator import Answer

    class Fixed:
        embedder = HashEmbedder()

        def generate(self, question, passages):
            text = "The desk is managed by Awa Sowe." if len(passages) == 2 else "I am not sure."
            return Answer(text, (), "grounded", ())

    ps = [Passage(id=f"P{i}", topic="t", version="current", source="s", illustrative=True, title="t", text="x")
          for i in range(2)]
    g = AnswerGame("Who?", ps, Fixed(), "key_match", key=r"Awa Sowe")
    assert g.value((0, 1)) == 1.0 and g.value((0,)) == 0.0
