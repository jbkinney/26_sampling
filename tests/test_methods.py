"""Tests for the benchmark baselines in ``figures.benchmark_methods``."""

import numpy as np
import pytest
from fujisampler import Landscape

from figures.benchmark_methods import sample_matched


# --------------------------------------------------------------------------
# _greedy_one: shared local-optimum stopping condition (random_pos vs. best).
# --------------------------------------------------------------------------
class TestGreedyOneLocalOptimum:
    def test_random_pos_breaks_immediately_when_no_move_helps(self):
        # A flat landscape: every character at every position has the same
        # trait contribution, so no single-site move ever changes phi. Both
        # variants must recognize "no improving position exists" and break
        # on the very first iteration, leaving the initial sequence intact.
        from figures.benchmark_methods import _greedy_one

        L, C = 4, 3
        Tstack = np.zeros((1, L, C))
        centroid = np.array([5.0])  # unreachable, but irrelevant here
        never_accept = lambda phi: False

        rng_expected = np.random.default_rng(1)
        expected_seq = rng_expected.integers(0, C, size=L)

        rng = np.random.default_rng(1)
        seq, phi = _greedy_one(Tstack, centroid, never_accept, rng,
                               max_iter=L, random_pos=True)
        np.testing.assert_array_equal(seq, expected_seq)
        assert phi[0] == 0.0

    def test_random_pos_converges_to_same_optimum_as_best_pos(self):
        # Single trait; character 1 strictly beats character 0 everywhere,
        # so both variants must land on the same (unique) optimal sequence,
        # random_pos within its max_iter=L step cap.
        from figures.benchmark_methods import _greedy_one

        L, C = 6, 2
        theta = np.zeros((L, C))
        theta[:, 1] = 10.0
        Tstack = theta[None, :, :]
        centroid = np.array([10.0 * L])
        never_accept = lambda phi: False

        rng = np.random.default_rng(0)
        seq_best, phi_best = _greedy_one(Tstack, centroid, never_accept, rng,
                                         max_iter=L, random_pos=False)
        rng = np.random.default_rng(0)
        seq_rand, phi_rand = _greedy_one(Tstack, centroid, never_accept, rng,
                                         max_iter=L, random_pos=True)

        assert np.all(seq_best == 1)
        assert np.all(seq_rand == 1)
        assert phi_best[0] == pytest.approx(10.0 * L)
        assert phi_rand[0] == pytest.approx(10.0 * L)


# --------------------------------------------------------------------------
# sample_matched: every returned sequence lands in its target box.
# --------------------------------------------------------------------------
class TestSampleMatched:
    @pytest.fixture
    def thetas2(self):
        rng = np.random.default_rng(1)
        return [rng.standard_normal((8, 4)), rng.standard_normal((8, 4))]

    @pytest.mark.parametrize("method", ['greedy_best_pos', 'greedy_rand_pos',
                                        'gradient_ascent'])
    def test_k1_shapes_and_tolerance(self, thetas2, method):
        thetas = thetas2[:1]
        pool = np.array([0.0, 0.5, 1.0])
        idx, phi = sample_matched(method, thetas, pool, sigma=1.0, n=20,
                                  seed=0, tol_frac=0.2, time_budget_s=5.0)
        assert idx.shape == (len(phi), 8) and phi.shape == (len(idx), 1)
        # Each hit is within tol of some pool value.
        d = np.abs(phi[:, 0][:, None] - pool[None, :]).min(axis=1)
        assert np.all(d <= 0.2 + 1e-9)

    def test_k2_phi_is_kvector(self, thetas2):
        pool = np.array([[0.0, 0.0], [0.5, -0.5]])
        idx, phi = sample_matched('greedy_best_pos', thetas2, pool,
                                  sigma=[1.0, 1.0], n=10, seed=0,
                                  tol_frac=0.3, time_budget_s=5.0)
        assert phi.shape == (len(idx), 2)

    def test_empty_pool_returns_empty(self, thetas2):
        idx, phi = sample_matched('greedy_best_pos', thetas2,
                                  np.zeros((0, 2)), sigma=1.0, n=5)
        assert idx.shape == (0, 8) and phi.shape == (0, 2)


def test_benchmark_baselines_respect_exclusions():
    th = np.full((6, 4), np.nan)
    th[:, [0, 1]] = np.array([1.0, -1.0])
    ls = Landscape(theta=th, alphabet='dna')
    thetas = [ls._theta]
    pool = np.array([0.0, 2.0, -2.0])
    for method in ('greedy_best_pos', 'greedy_rand_pos',
                   'gradient_ascent'):
        idx, phi = sample_matched(method, thetas, pool, sigma=1.0, n=10,
                                  seed=0, logw=ls._logw)
        assert (idx < ls.factors.n_levels[None, :]).all(), method
