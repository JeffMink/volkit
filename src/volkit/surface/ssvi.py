"""SSVI surface fit (Gatheral and Jacquier, 2014).

SSVI writes the total implied variance of the whole surface in terms of the
at-the-money total variance theta_t = w(0, t) of each expiry and a few global
parameters:

    w(k, theta) = theta / 2 [1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)]

with phi = phi(theta). volkit uses the power-law curvature

    phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)).

No static arbitrage (Gatheral and Jacquier, 2014, Theorems 4.1 and 4.2 and
Section 4.4). The surface is free of calendar and butterfly arbitrage if

* theta_t is non-decreasing in t,
* eta (1 + |rho|) <= 2 and 0 < gamma <= 1/2.

Then theta phi (1 + |rho|) < 4 and theta phi^2 (1 + |rho|) <= 4 (butterfly),
and 0 <= d(theta phi)/d theta <= (1 + sqrt(1 - rho^2)) phi / rho^2
(calendar) hold for every theta > 0; see ``docs/theory.md``.

Each SSVI slice is a raw SVI slice with

    a = theta (1 - rho^2) / 2,  b = theta phi / 2,  rho,
    m = -rho / phi,             sigma = sqrt(1 - rho^2) / phi,

so the fitted surface is returned in raw SVI form and checked with
:func:`volkit.surface.svi.check_arbitrage`.

Fit. theta_t is taken from the raw SVI fit of each expiry at k = 0 and made
non-decreasing in T by weighted isotonic regression (weights: number of
quotes). Then (rho, eta, gamma) minimise the sum of squared errors in total
variance over all quotes, with SLSQP under the bounds and the two smooth
constraints eta (1 + rho) <= 2 and eta (1 - rho) <= 2, from 15 starting
points; the best result is kept.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression, minimize

from volkit.surface.svi import (
    PARAM_NAMES,
    SVIParams,
    params_from_row,
    svi_total_variance,
)

FloatArray = NDArray[np.float64]

RHO_BOUNDS = (-0.999, 0.999)
ETA_MIN = 1e-6
GAMMA_BOUNDS = (0.01, 0.5)
RHO_STARTS = np.linspace(-0.9, 0.9, 5)
GAMMA_STARTS = (0.1, 0.3, 0.5)
FTOL = 1e-12  # objective is the SSE in units of mean(w)^2
MAXITER = 500


@dataclass(frozen=True)
class SSVIParams:
    """Global SSVI parameters with power-law phi.

    phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma))
    """

    rho: float
    eta: float
    gamma: float


@dataclass(frozen=True)
class SSVIFit:
    """Result of :func:`fit_ssvi`.

    Attributes:
        params: fitted parameters.
        rmse: root-mean-square error in total variance, sqrt(mean((w_fit - w)^2)).
        n_points: number of points fitted.
        success: whether SLSQP reported convergence for the best start.
    """

    params: SSVIParams
    rmse: float
    n_points: int
    success: bool


def ssvi_phi(theta: ArrayLike, p: SSVIParams) -> FloatArray:
    """Power-law curvature phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma))."""
    th = np.asarray(theta, dtype=float)
    out: FloatArray = p.eta * th ** (-p.gamma) * (1.0 + th) ** (p.gamma - 1.0)
    return out


def ssvi_total_variance(k: ArrayLike, theta: ArrayLike, p: SSVIParams) -> FloatArray:
    """SSVI total variance, broadcast over k and theta.

    w(k, theta) = theta / 2 [1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)]
    """
    kk = np.asarray(k, dtype=float)
    th = np.asarray(theta, dtype=float)
    phi = ssvi_phi(th, p)
    u = phi * kk + p.rho
    out: FloatArray = (
        0.5 * th * (1.0 + p.rho * phi * kk + np.sqrt(u * u + 1.0 - p.rho**2))
    )
    return out


def ssvi_to_svi(theta: float, p: SSVIParams) -> SVIParams:
    """Raw SVI parameters of the SSVI slice with ATM total variance theta.

    a = theta (1 - rho^2) / 2,  b = theta phi / 2,  rho,
    m = -rho / phi,             sigma = sqrt(1 - rho^2) / phi
    """
    phi = float(ssvi_phi(theta, p))
    return SVIParams(
        a=0.5 * theta * (1.0 - p.rho**2),
        b=0.5 * theta * phi,
        rho=p.rho,
        m=-p.rho / phi,
        sigma=float(np.sqrt(1.0 - p.rho**2)) / phi,
    )


def atm_theta(svi_fits: pd.DataFrame) -> pd.DataFrame:
    """ATM total variance per expiry, made non-decreasing in T.

    theta_raw = w_SVI(0) of each expiry's raw SVI fit. theta is the weighted
    isotonic regression of theta_raw on T (the non-decreasing sequence that
    minimises sum n_i (theta_i - theta_raw_i)^2, with n_i the number of
    quotes, or 1 if ``svi_fits`` has no ``n_points`` column). Violating
    neighbours are replaced by their weighted mean.

    Args:
        svi_fits: output of :func:`volkit.surface.svi.fit_svi_surface`.

    Returns:
        Columns ``expiry``, ``T``, ``theta_raw`` and ``theta``, sorted by T.

    Raises:
        ValueError: if any theta_raw is not strictly positive.
    """
    fits = svi_fits.sort_values("T").reset_index(drop=True)
    theta_raw = np.array(
        [float(svi_total_variance(0.0, params_from_row(r))) for _, r in fits.iterrows()]
    )
    if np.any(theta_raw <= 0):
        raise ValueError("ATM total variance must be strictly positive")
    if "n_points" in fits.columns:
        weights = fits["n_points"].to_numpy(dtype=float)
    else:
        weights = np.ones(len(fits))
    theta = isotonic_regression(theta_raw, weights=weights, increasing=True).x
    return pd.DataFrame(
        {
            "expiry": fits["expiry"],
            "T": fits["T"],
            "theta_raw": theta_raw,
            "theta": theta,
        }
    )


def _objective(
    x: FloatArray, k: FloatArray, theta: FloatArray, w: FloatArray, scale: float
) -> tuple[float, FloatArray]:
    """Scaled SSE sum (w_fit - w)^2 / scale and its gradient in (rho, eta, gamma).

    With u = phi k + rho and s = sqrt(u^2 + 1 - rho^2):

        dw/drho = theta / 2 (phi k + phi k / s)
        dw/dphi = theta / 2 (rho k + u k / s)
        dphi/deta = phi / eta,   dphi/dgamma = phi ln((1 + theta) / theta)
    """
    rho, eta, gamma = x
    phi = eta * theta ** (-gamma) * (1.0 + theta) ** (gamma - 1.0)
    u = phi * k + rho
    s = np.sqrt(u * u + 1.0 - rho * rho)
    resid = 0.5 * theta * (1.0 + rho * phi * k + s) - w
    dw_drho = 0.5 * theta * phi * k * (1.0 + 1.0 / s)
    dw_dphi = 0.5 * theta * k * (rho + u / s)
    dw_deta = dw_dphi * phi / eta
    dw_dgamma = dw_dphi * phi * np.log1p(1.0 / theta)
    grad = 2.0 * np.array([resid @ dw_drho, resid @ dw_deta, resid @ dw_dgamma])
    return float(resid @ resid) / scale, grad / scale


# Constraints 2 - eta (1 + rho) >= 0 and 2 - eta (1 - rho) >= 0.
_CONSTRAINTS = (
    {
        "type": "ineq",
        "fun": lambda x: 2.0 - x[1] * (1.0 + x[0]),
        "jac": lambda x: np.array([-x[1], -(1.0 + x[0]), 0.0]),
    },
    {
        "type": "ineq",
        "fun": lambda x: 2.0 - x[1] * (1.0 - x[0]),
        "jac": lambda x: np.array([x[1], -(1.0 - x[0]), 0.0]),
    },
)


def _project(x: FloatArray) -> FloatArray:
    """Clip (rho, eta, gamma) to the bounds and to eta <= 2 / (1 + |rho|).

    SLSQP can stop slightly outside the feasible set (by up to about 1e-3 in
    eta when it ends with status 8 at a corner), so each result is projected
    before the starts are compared. This keeps the output arbitrage-free.
    """
    rho = float(np.clip(x[0], *RHO_BOUNDS))
    gamma = float(np.clip(x[2], *GAMMA_BOUNDS))
    eta = float(np.clip(x[1], ETA_MIN, 2.0 / (1.0 + abs(rho))))
    return np.array([rho, eta, gamma])


def fit_ssvi(
    k: ArrayLike,
    theta: ArrayLike,
    w: ArrayLike,
    *,
    rho_starts: ArrayLike = RHO_STARTS,
    gamma_starts: ArrayLike = GAMMA_STARTS,
) -> SSVIFit:
    """Fit (rho, eta, gamma) of power-law SSVI to quotes with known theta.

    Minimises sum_i (w(k_i, theta_i) - w_i)^2 with SLSQP under the bounds
    rho in [-0.999, 0.999], eta >= 1e-6, gamma in [0.01, 0.5] and the
    constraints eta (1 + rho) <= 2, eta (1 - rho) <= 2 (no static arbitrage).
    One SLSQP run starts from each pair (rho_0, gamma_0) of the two start
    lists, with eta_0 = 1 / (1 + |rho_0|) (half the largest allowed). Each
    result is clipped to the feasible set (SLSQP can end slightly outside it)
    and the one with the lowest objective is kept.

    Args:
        k: log-moneyness of each quote.
        theta: ATM total variance of each quote's expiry (> 0).
        w: market total variance of each quote.
        rho_starts: starting values of rho.
        gamma_starts: starting values of gamma.

    Returns:
        :class:`SSVIFit`.
    """
    kk, th, ww = np.broadcast_arrays(
        np.asarray(k, dtype=float),
        np.asarray(theta, dtype=float),
        np.asarray(w, dtype=float),
    )
    kk, th, ww = kk.ravel(), th.ravel(), ww.ravel()
    if np.any(th <= 0):
        raise ValueError("theta must be strictly positive")
    scale = float(np.mean(ww)) ** 2
    bounds = [RHO_BOUNDS, (ETA_MIN, None), GAMMA_BOUNDS]

    best: tuple[float, FloatArray, bool] | None = None
    for rho0 in np.atleast_1d(np.asarray(rho_starts, dtype=float)):
        for gamma0 in np.atleast_1d(np.asarray(gamma_starts, dtype=float)):
            x0 = np.array([rho0, 1.0 / (1.0 + abs(rho0)), gamma0])
            res = minimize(
                _objective,
                x0,
                args=(kk, th, ww, scale),
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=_CONSTRAINTS,
                options={"ftol": FTOL, "maxiter": MAXITER},
            )
            x = _project(res.x)
            f = _objective(x, kk, th, ww, scale)[0]
            if best is None or f < best[0]:
                best = (f, x, bool(res.success))
    assert best is not None
    rho, eta, gamma = (float(v) for v in best[1])
    params = SSVIParams(rho=rho, eta=eta, gamma=gamma)
    resid = ssvi_total_variance(kk, th, params) - ww
    return SSVIFit(
        params=params,
        rmse=float(np.sqrt(np.mean(resid**2))),
        n_points=int(kk.size),
        success=best[2],
    )


def fit_ssvi_surface(
    raw: pd.DataFrame, svi_fits: pd.DataFrame
) -> tuple[SSVIParams, pd.DataFrame]:
    """Fit power-law SSVI to a raw surface, with theta_t from raw SVI.

    theta_t comes from :func:`atm_theta`; (rho, eta, gamma) from
    :func:`fit_ssvi` on all quotes of the expiries in ``svi_fits``.

    Args:
        raw: output of :func:`volkit.surface.raw.raw_surface`, with columns
            ``expiry``, ``T``, ``k``, ``w`` and ``iv``.
        svi_fits: output of :func:`volkit.surface.svi.fit_svi_surface` for
            the same surface.

    Returns:
        The fitted :class:`SSVIParams`, and one row per expiry, sorted by T,
        with the same columns as :func:`~volkit.surface.svi.fit_svi_surface`
        (each slice in raw SVI form, see :func:`ssvi_to_svi`; ``success`` is
        the global fit's flag) plus ``theta_raw`` and ``theta``. The frame can
        be passed to :func:`~volkit.surface.svi.check_arbitrage`.
    """
    thetas = atm_theta(svi_fits)
    quotes = raw.merge(thetas[["expiry", "theta"]], on="expiry", how="inner")
    fit = fit_ssvi(quotes["k"], quotes["theta"], quotes["w"])

    rows = []
    for _, t in thetas.iterrows():
        g = quotes[quotes["expiry"] == t["expiry"]]
        k = g["k"].to_numpy()
        theta = float(t["theta"])
        w_fit = ssvi_total_variance(k, theta, fit.params)
        svi = ssvi_to_svi(theta, fit.params)
        T = float(t["T"])
        rows.append(
            {
                "expiry": t["expiry"],
                "T": T,
                **{n: getattr(svi, n) for n in PARAM_NAMES},
                "k_min": float(k.min()),
                "k_max": float(k.max()),
                "n_points": int(k.size),
                "rmse_w": float(np.sqrt(np.mean((w_fit - g["w"].to_numpy()) ** 2))),
                "rmse_iv": float(
                    np.sqrt(np.mean((np.sqrt(w_fit / T) - g["iv"].to_numpy()) ** 2))
                ),
                "success": fit.success,
                "theta_raw": float(t["theta_raw"]),
                "theta": theta,
            }
        )
    return fit.params, pd.DataFrame(rows)
