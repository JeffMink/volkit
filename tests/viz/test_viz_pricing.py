"""Pricer figures plot the library's numbers."""

import numpy as np

from volkit.pricing import binomial_price, bs_price, mc_price
from volkit.viz import (
    american_european_figure,
    mc_convergence_figure,
    tree_convergence_figure,
)

ARGS = (100.0, 100.0, 1.0, 0.05, 0.2)  # S, K, T, r, sigma


def test_mc_convergence_figure() -> None:
    n = (2_000, 20_000)
    fig = mc_convergence_figure(*ARGS, n_paths=n, seed=7)
    plain = next(t for t in fig.data if t.name == "MC plain")
    for i, m in enumerate(n):
        res = mc_price(*ARGS, 0.0, True, m, False, False, seed=7 + i)
        assert plain.y[i] == res.price
        assert plain.error_y.array[i] == 2 * res.stderr
    reduced = next(t for t in fig.data if t.name.startswith("MC antithetic"))
    assert np.all(np.asarray(reduced.error_y.array) < np.asarray(plain.error_y.array))
    bs = float(bs_price(*ARGS))
    assert fig.layout.shapes[0].y0 == bs


def test_tree_convergence_figure() -> None:
    n = (50, 100, 200)
    fig = tree_convergence_figure(*ARGS, call=False, n_steps=n)
    bs = float(bs_price(*ARGS, call=False))
    err = [abs(binomial_price(*ARGS, 0.0, False, m) - bs) for m in n]
    np.testing.assert_allclose(fig.data[0].y, err, rtol=1e-14)
    c = float(np.median(np.asarray(n) * np.asarray(err)))
    np.testing.assert_allclose(fig.data[1].y, c / np.asarray(n))


def test_american_european_figure() -> None:
    K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
    fig = american_european_figure(K, T, r, sigma, n_points=9, n_steps=200)
    S = np.asarray(fig.data[0].x)
    amer, euro, intrinsic, premium = (np.asarray(t.y) for t in fig.data)
    np.testing.assert_allclose(euro, bs_price(S, K, T, r, sigma, 0.0, False))
    assert amer[3] == binomial_price(float(S[3]), K, T, r, sigma, 0.0, False, 200, True)
    np.testing.assert_allclose(premium, amer - euro)
    assert np.all(amer >= intrinsic - 1e-12)
    assert np.all(premium >= -1e-12)
