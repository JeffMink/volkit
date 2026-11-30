"""Tests for the SSVI surface fit."""

import numpy as np
import pandas as pd
import pytest

from volkit.surface import (
    SSVIParams,
    atm_theta,
    butterfly_g,
    check_arbitrage,
    fit_ssvi,
    fit_ssvi_surface,
    fit_svi_surface,
    ssvi_phi,
    ssvi_to_svi,
    ssvi_total_variance,
    svi_total_variance,
)
from volkit.surface.ssvi import _objective
from volkit.surface.svi import PARAM_NAMES

# SPX-like: steep negative skew, eta (1 + |rho|) = 1.87 <= 2.
SPX_LIKE = SSVIParams(rho=-0.7, eta=1.1, gamma=0.4)
FIT_CASES = [
    SPX_LIKE,
    SSVIParams(rho=-0.4, eta=0.6, gamma=0.25),
    SSVIParams(rho=0.2, eta=1.5, gamma=0.5),  # on the boundary eta (1 + |rho|) = 1.8
    SSVIParams(rho=-0.9, eta=2.0 / 1.9, gamma=0.1),  # constraint active
]
EXPIRIES = np.array([0.03, 0.08, 0.25, 0.5, 1.0, 2.0])
THETAS = 0.04 * EXPIRIES  # 20% ATM vol
K = np.linspace(-0.6, 0.4, 21)


def _quotes(p: SSVIParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, th = np.meshgrid(K, THETAS)
    return k.ravel(), th.ravel(), ssvi_total_variance(k, th, p).ravel()


def _svi_rows(p: SSVIParams, thetas: np.ndarray) -> pd.DataFrame:
    """fit_svi_surface-like frame of SSVI slices (no fitting)."""
    rows = []
    for i, (T, th) in enumerate(zip(EXPIRIES, thetas, strict=True)):
        svi = ssvi_to_svi(float(th), p)
        rows.append(
            {
                "expiry": f"e{i}",
                "T": T,
                **{n: getattr(svi, n) for n in PARAM_NAMES},
                "k_min": K[0],
                "k_max": K[-1],
                "n_points": K.size,
            }
        )
    return pd.DataFrame(rows)


def _raw(p: SSVIParams) -> pd.DataFrame:
    frames = []
    for i, (T, th) in enumerate(zip(EXPIRIES, THETAS, strict=True)):
        w = ssvi_total_variance(K, th, p)
        frames.append(
            pd.DataFrame(
                {"expiry": f"e{i}", "T": T, "k": K, "w": w, "iv": np.sqrt(w / T)}
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_atm_total_variance_is_theta() -> None:
    np.testing.assert_allclose(
        ssvi_total_variance(0.0, THETAS, SPX_LIKE), THETAS, rtol=1e-15
    )


def test_phi_power_law() -> None:
    p = SSVIParams(rho=0.0, eta=1.3, gamma=0.5)
    th = np.array([0.01, 0.1, 1.0])
    np.testing.assert_allclose(
        ssvi_phi(th, p), 1.3 / np.sqrt(th * (1 + th)), rtol=1e-15
    )


@pytest.mark.parametrize("seed", range(5))
def test_ssvi_slice_equals_raw_svi_slice(seed: int) -> None:
    rng = np.random.default_rng(seed)
    rho = rng.uniform(-0.95, 0.95)
    p = SSVIParams(
        rho=rho, eta=rng.uniform(0.1, 2 / (1 + abs(rho))), gamma=rng.uniform(0.01, 0.5)
    )
    k = np.linspace(-2, 2, 101)
    for th in rng.uniform(1e-3, 1.0, 5):
        np.testing.assert_allclose(
            svi_total_variance(k, ssvi_to_svi(th, p)),
            ssvi_total_variance(k, th, p),
            rtol=1e-13,
            atol=1e-15,
        )


@pytest.mark.parametrize("seed", range(10))
def test_power_law_conditions_give_no_static_arbitrage(seed: int) -> None:
    """eta (1 + |rho|) <= 2, gamma <= 1/2 and increasing theta: no arbitrage."""
    rng = np.random.default_rng(seed)
    rho = rng.uniform(-0.99, 0.99)
    p = SSVIParams(rho=rho, eta=2 / (1 + abs(rho)), gamma=rng.uniform(0.01, 0.5))
    thetas = np.sort(rng.uniform(1e-4, 2.0, EXPIRIES.size))
    checked = check_arbitrage(_svi_rows(p, thetas))
    assert checked["butterfly_ok"].all()
    assert checked["calendar_ok"].all()
    assert checked["butterfly_ok_data"].all()
    assert checked["calendar_ok_data"].all()

    # Gatheral-Jacquier sufficient conditions, checked directly on a theta grid.
    th = np.geomspace(1e-6, 1e3, 2001)
    phi = ssvi_phi(th, p)
    assert np.all(th * phi * (1 + abs(rho)) < 4)
    assert np.all(th * phi**2 * (1 + abs(rho)) <= 4 + 1e-12)
    d_thphi = np.gradient(th * phi, th)
    assert np.all(d_thphi >= 0)
    if rho != 0:
        assert np.all(d_thphi <= (1 + np.sqrt(1 - rho**2)) / rho**2 * phi)


def test_large_eta_has_butterfly_arbitrage() -> None:
    p = SSVIParams(rho=-0.9, eta=4.0, gamma=0.5)  # eta (1 + |rho|) = 7.6
    k = np.linspace(-1.5, 1.5, 1001)
    assert butterfly_g(k, ssvi_to_svi(0.04, p)).min() < -0.1


def test_decreasing_theta_is_calendar_arbitrage() -> None:
    thetas = THETAS.copy()
    thetas[3] = thetas[2] * 0.9
    checked = check_arbitrage(_svi_rows(SPX_LIKE, thetas))
    assert not checked["calendar_ok"].iloc[3]
    assert checked["calendar_ok"].drop(index=3).all()


def test_atm_theta_keeps_increasing_sequence() -> None:
    out = atm_theta(_svi_rows(SPX_LIKE, THETAS).iloc[::-1])  # unsorted input
    np.testing.assert_allclose(out["T"], EXPIRIES)
    np.testing.assert_allclose(out["theta_raw"], THETAS, rtol=1e-14)
    np.testing.assert_allclose(out["theta"], THETAS, rtol=1e-14)


def test_atm_theta_pools_violation_with_weights() -> None:
    thetas = THETAS.copy()
    thetas[3] = 0.009  # below thetas[2] = 0.01
    fits = _svi_rows(SPX_LIKE, thetas)
    fits.loc[2, "n_points"] = 30
    fits.loc[3, "n_points"] = 10
    out = atm_theta(fits)
    pooled = (30 * 0.01 + 10 * 0.009) / 40
    np.testing.assert_allclose(out["theta"].iloc[2:4], [pooled, pooled], rtol=1e-14)
    np.testing.assert_allclose(
        out["theta"].drop(index=[2, 3]), np.delete(thetas, [2, 3])
    )
    assert np.all(np.diff(out["theta"]) >= 0)


def test_atm_theta_rejects_non_positive() -> None:
    fits = _svi_rows(SPX_LIKE, THETAS)
    fits.loc[0, "a"] = -1.0
    with pytest.raises(ValueError):
        atm_theta(fits)


def test_objective_gradient_matches_finite_differences() -> None:
    k, th, w = _quotes(SPX_LIKE)
    rng = np.random.default_rng(0)
    w = w * (1 + 0.05 * rng.standard_normal(w.size))
    x = np.array([-0.5, 0.9, 0.3])
    _, grad = _objective(x, k, th, w, 1.0)
    h = 1e-7
    fd = [
        (
            _objective(x + h * e, k, th, w, 1.0)[0]
            - _objective(x - h * e, k, th, w, 1.0)[0]
        )
        / (2 * h)
        for e in np.eye(3)
    ]
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


@pytest.mark.parametrize("p", FIT_CASES)
def test_fit_recovers_exact_ssvi(p: SSVIParams) -> None:
    fit = fit_ssvi(*_quotes(p))
    assert fit.success
    assert fit.rmse < 1e-9
    assert fit.params.rho == pytest.approx(p.rho, abs=1e-6)
    assert fit.params.eta == pytest.approx(p.eta, abs=1e-6)
    assert fit.params.gamma == pytest.approx(p.gamma, abs=1e-6)
    assert fit.n_points == K.size * THETAS.size


@pytest.mark.parametrize("seed", range(5))
def test_fit_respects_constraints_on_noisy_data(seed: int) -> None:
    """Data with too much curvature: the fit must stay in the arbitrage-free set."""
    rng = np.random.default_rng(seed)
    k, th, _ = _quotes(SPX_LIKE)
    w = ssvi_total_variance(k, th, SSVIParams(rho=-0.9, eta=4.0, gamma=0.6))
    w = w * (1 + 0.02 * rng.standard_normal(w.size))
    p = fit_ssvi(k, th, w).params
    assert -0.999 <= p.rho <= 0.999
    assert 0.01 <= p.gamma <= 0.5
    assert p.eta * (1 + abs(p.rho)) <= 2 + 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_multi_start_no_worse_than_single_start(seed: int) -> None:
    rng = np.random.default_rng(seed)
    k, th, w = _quotes(SPX_LIKE)
    w = w * (1 + 0.03 * rng.standard_normal(w.size))
    multi = fit_ssvi(k, th, w)
    for rho0 in (-0.9, 0.0, 0.9):
        single = fit_ssvi(k, th, w, rho_starts=[rho0], gamma_starts=[0.3])
        assert multi.rmse <= single.rmse + 1e-12


def test_fit_noise_level() -> None:
    rng = np.random.default_rng(1)
    k, th, w = _quotes(SPX_LIKE)
    noise = 1e-4 * rng.standard_normal(w.size)
    fit = fit_ssvi(k, th, w + noise)
    assert fit.rmse <= np.sqrt(np.mean(noise**2))
    assert fit.rmse > 0.9 * np.sqrt(np.mean(noise**2))


def test_fit_rejects_non_positive_theta() -> None:
    with pytest.raises(ValueError):
        fit_ssvi([0.0, 0.1], [0.04, 0.0], [0.04, 0.05])


def test_fit_ssvi_surface_end_to_end() -> None:
    raw = _raw(SPX_LIKE)
    svi_fits = fit_svi_surface(raw)
    params, surface = fit_ssvi_surface(raw.sample(frac=1, random_state=0), svi_fits)

    assert params.rho == pytest.approx(SPX_LIKE.rho, abs=1e-6)
    assert params.eta == pytest.approx(SPX_LIKE.eta, abs=1e-6)
    assert params.gamma == pytest.approx(SPX_LIKE.gamma, abs=1e-6)
    assert set(svi_fits.columns) <= set(surface.columns)
    np.testing.assert_allclose(surface["T"], EXPIRIES)
    np.testing.assert_allclose(surface["theta"], THETAS, rtol=1e-6)
    assert (surface["rmse_iv"] < 1e-7).all()
    assert (surface["n_points"] == K.size).all()

    checked = check_arbitrage(surface)
    for col in ("butterfly_ok", "calendar_ok", "butterfly_ok_data", "calendar_ok_data"):
        assert checked[col].all()
