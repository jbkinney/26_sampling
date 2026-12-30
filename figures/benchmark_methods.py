"""Search-based baseline methods for the benchmark (Fig. 4).

:func:`sample_matched` drives two greedy searches and a softmax-PWM gradient
ascent so that they reproduce the trait distribution of a reference
FujiSampler library. Unlike tilted sampling, these methods explore sequence
space iteratively and do **not** draw from a maximum-entropy distribution.

Every function here is K-agnostic: the trait model is a list of ``K``
``(L, C)`` arrays, or their ``(K, L, C)`` stack.
"""

import numpy as np

from fujisampler._cgf import allowed
from fujisampler._draw import draw_indices
from fujisampler._targets import _deadline


def _phi_multi(thetas, seqs):
    """Trait matrix of shape (n, K) for integer-encoded ``seqs`` (n, L)."""
    L = thetas[0].shape[0]
    pos = np.arange(L)
    return np.stack([t[pos[None, :], seqs].sum(axis=1) for t in thetas], axis=1)


def _softmax(eta, logw):
    """Row-wise softmax of ``eta``, with padded levels held at probability 0."""
    e = eta if logw is None else eta + logw
    e = e - e.max(axis=1, keepdims=True)
    ex = np.exp(e)
    return ex / ex.sum(axis=1, keepdims=True)


def _gradient_ascent_pwm(Tstack, centroid, *, lam, lr, n_iter, expired,
                         logw=None):
    """Optimize a softmax-relaxed PWM toward ``centroid``; return ``p`` (L, C).

    :func:`sample_matched` re-optimizes a fresh PWM for each drawn ``phi*``.
    """
    K, L, C = Tstack.shape
    eta = np.zeros((L, C))
    for _ in range(n_iter):
        if expired():
            break
        p = _softmax(eta, logw)
        phi_per_pos = (p[None, :, :] * Tstack).sum(axis=2)          # (K, L)
        diff = phi_per_pos.sum(axis=1) - centroid                   # (K,)
        per_pos_dev = Tstack - phi_per_pos[:, :, None]
        grad_sq = 2.0 * (diff[:, None, None] * per_pos_dev).sum(axis=0) * p
        log_p = np.log(np.clip(p, 1e-300, None))
        H_l = -(p * log_p).sum(axis=1)
        grad_H = -p * (log_p + H_l[:, None])
        eta -= lr * (grad_sq - lam * grad_H)
        if np.sum(diff * diff) < 1e-8:
            break
    return _softmax(eta, logw)


def sample_matched(method, thetas, phi_pool, sigma, n, *, seed=None,
                   tol_frac=0.1, time_budget_s=None, max_iter=None,
                   lam=1e-3, lr=0.5, logw=None):
    """Matched-target baseline driver for the benchmark (Fig. 4).

    Rather than steer every sequence toward a single fixed target, this driver
    makes a search method reproduce the *trait distribution* realized by a
    FujiSampler run: for each sequence it draws a target ``phi*`` uniformly (with
    replacement) from ``phi_pool`` -- the trait values of the sequences
    FujiSampler actually produced -- and runs ``method`` until the search lands
    within an axis-aligned box of half-width ``tol_frac * sigma`` about that
    ``phi*`` (or the shared time/iteration budget is exhausted).

    Parameters
    ----------
    method : {'greedy_best_pos', 'greedy_rand_pos', 'gradient_ascent'}
        Which search core to drive per target.
    thetas : list of (L, C) ndarray
        The ``K`` additive-trait models.
    phi_pool : ndarray, shape (P,) or (P, K)
        Trait values realized by the reference FujiSampler run to match. A ``(P,)``
        pool is treated as ``K=1``.
    sigma : float or array_like, shape (K,)
        Per-trait standard deviation of ``phi_pool`` (the termination scale).
    n : int
        Number of sequences to produce.
    seed : int, optional
        Random seed for target draws and the search cores.
    tol_frac : float
        Termination half-width as a fraction of ``sigma`` (default ``0.1``).
    time_budget_s, max_iter : optional
        Shared budget forwarded to the search core (per remaining wall-clock and
        per-sequence search effort, respectively).

    Returns
    -------
    (indices, phi) : (ndarray (m, L), ndarray (m, K))
        The ``m <= n`` sequences that hit their target box within budget.
    """
    L, C = thetas[0].shape
    K = len(thetas)
    phi_pool = np.asarray(phi_pool, dtype=float)
    if phi_pool.ndim == 1:
        phi_pool = phi_pool[:, None]
    if phi_pool.shape[0] == 0:
        return np.zeros((0, L), dtype=int), np.zeros((0, K))
    tol = tol_frac * np.broadcast_to(np.asarray(sigma, dtype=float), (K,))
    rng = np.random.default_rng(seed)
    Tstack = np.stack(thetas, axis=0)                       # (K, L, C)
    expired = _deadline(time_budget_s)
    n_iter = max_iter or (2000 if method == 'gradient_ascent'
                          else (L if method == 'greedy_best_pos' else 2 * L))

    out_seqs, out_phi = [], []
    idx = rng.integers(0, phi_pool.shape[0], size=n)
    for i in range(n):
        if expired():
            break
        phi_star = phi_pool[idx[i]]

        def accept(phi_vec, _ps=phi_star):
            return bool(np.all(np.abs(phi_vec - _ps) <= tol))

        if method == 'gradient_ascent':
            p = _gradient_ascent_pwm(Tstack, phi_star, lam=lam, lr=lr,
                                     n_iter=n_iter, expired=expired,
                                     logw=logw)
            cand = draw_indices(p, 1, rng)[0]
            phi = _phi_multi(thetas, cand[None, :])[0]
        else:
            random_pos = (method == 'greedy_rand_pos')
            cand, phi = _greedy_one(Tstack, phi_star, accept, rng,
                                    max_iter=n_iter, random_pos=random_pos,
                                    logw=logw)
        if accept(phi):
            out_seqs.append(cand)
            out_phi.append(phi)
    return _stack(out_seqs, out_phi, L, K)


def _greedy_one(Tstack, centroid, accept, rng, *, max_iter, random_pos,
                logw=None):
    """One greedy search from a random start toward ``centroid`` (K-agnostic).

    Returns ``(seq, phi)`` for the final sequence, whether or not it entered the
    accept region (the caller checks ``accept``).
    """
    K, L, C = Tstack.shape
    pos = np.arange(L)
    cen2 = centroid[:, None, None]                           # (K, 1, 1)
    # Start from a random object, and never move to a level that is not in
    # the model: padded levels are drawn with probability 0 and their
    # squared error is +inf, so no argmin can select one.
    if logw is None:
        real = None
        seq = rng.integers(0, C, size=L)
    else:
        real = allowed(Tstack[0], logw)
        n_levels = real.sum(axis=1)
        seq = np.minimum((rng.random(L) * n_levels).astype(int),
                         n_levels - 1)
    phi = Tstack[:, pos, seq].sum(axis=1)                   # (K,)
    err = float(np.sum((phi - centroid) ** 2))
    for _ in range(max_iter):
        if accept(phi):
            break
        # Shared (L, C) squared-error grid: err_grid[l, c] is the error that
        # would result from setting position l to character c, all else fixed.
        current = Tstack[:, pos, seq]                        # (K, L)
        phi_after = (phi[:, None] - current)[:, :, None] + Tstack
        err_grid = ((phi_after - cen2) ** 2).sum(axis=0)      # (L, C)
        if real is not None:
            err_grid = np.where(real, err_grid, np.inf)
        if random_pos:
            best_err_per_pos = err_grid.min(axis=1)           # (L,)
            improving = np.flatnonzero(best_err_per_pos < err)
            if improving.size == 0:
                break
            l_best = int(improving[rng.integers(0, improving.size)])
            c_best = int(np.argmin(err_grid[l_best]))
        else:
            l_best, c_best = np.unravel_index(np.argmin(err_grid), err_grid.shape)
            if err_grid[l_best, c_best] >= err:
                break
        seq[l_best] = c_best
        phi = phi_after[:, l_best, c_best]
        err = float(err_grid[l_best, c_best])
    return seq.copy(), phi.copy()


def _stack(out_seqs, out_phi, L, K):
    if not out_seqs:
        return np.zeros((0, L), dtype=int), np.zeros((0, K))
    return np.asarray(out_seqs, dtype=int), np.asarray(out_phi, dtype=float)
