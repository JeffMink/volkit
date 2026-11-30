"""Synthetic SPX-like option chain, for demos and end-to-end tests.

The chain is generated from a known model, so every step of the pipeline can
be checked against the truth:

* forward and discount factor from constant rates:
  F = S e^{(r - q) T},  D = e^{-r T};
* ATM implied vol sigma_atm(T) = 0.16 + 0.05 e^{-4 T}, so
  theta_T = sigma_atm(T)^2 T (increasing in T);
* smile from power-law SSVI with :data:`DEMO_SSVI`:
  w(k) = theta / 2 [1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)];
* mid price = Black-Scholes price at the smile vol times (1 + noise), with a
  bid-ask spread of 2% of mid but at least 0.10, rounded to the 0.05 tick.

It is labelled synthetic wherever it is shown. It contains no market data.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from volkit.pricing import bs_price
from volkit.surface.ssvi import SSVIParams, ssvi_total_variance
from volkit.surface.yahoo import TZ, Snapshot

FloatArray = NDArray[np.float64]

DEMO_SPOT = 5000.0
DEMO_RATE = 0.04
DEMO_DIVIDEND = 0.013
DEMO_SSVI = SSVIParams(rho=-0.7, eta=1.1, gamma=0.4)
DEMO_ASOF = pd.Timestamp("2026-01-02 16:00", tz=TZ)
DEMO_DAYS = (10, 17, 24, 31, 45, 59, 87, 122, 178, 269, 360, 542, 724)
TICK = 0.05


def demo_atm_vol(T: ArrayLike) -> FloatArray:
    """ATM implied vol of the demo surface: sigma_atm(T) = 0.16 + 0.05 e^{-4 T}."""
    out: FloatArray = 0.16 + 0.05 * np.exp(-4.0 * np.asarray(T, dtype=float))
    return out


def synthetic_snapshot(seed: int = 0, noise: float = 0.002) -> Snapshot:
    """Synthetic SPX-like chain of calls and puts on every strike.

    Strikes are multiples of 5 with log-moneyness k = ln(K / F) between
    -5 and +3 ATM standard deviations (sigma_atm sqrt(T)), spaced so that
    each expiry has about 60 strikes.

    Args:
        seed: seed of the price noise.
        noise: standard deviation of the relative noise on mid prices.

    Returns:
        :class:`~volkit.surface.yahoo.Snapshot` with root ``SPXW`` and
        16:00 ET expiries, asof :data:`DEMO_ASOF`.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for days in DEMO_DAYS:
        T = days / 365.0
        F = DEMO_SPOT * np.exp((DEMO_RATE - DEMO_DIVIDEND) * T)
        sd = float(demo_atm_vol(T)) * np.sqrt(T)
        lo, hi = F * np.exp(-5.0 * sd), F * np.exp(3.0 * sd)
        step = max(5.0, 5.0 * np.round((hi - lo) / 60.0 / 5.0))
        K = np.arange(np.ceil(lo / step) * step, hi, step)
        theta = float(demo_atm_vol(T)) ** 2 * T
        iv = np.sqrt(ssvi_total_variance(np.log(K / F), theta, DEMO_SSVI) / T)
        for call in (True, False):
            mid = bs_price(DEMO_SPOT, K, T, DEMO_RATE, iv, DEMO_DIVIDEND, call)
            mid = mid * (1.0 + noise * rng.standard_normal(K.size))
            half = np.maximum(0.01 * mid, 0.05)
            bid = np.maximum(np.round((mid - half) / TICK) * TICK, 0.0)
            ask = np.maximum(np.round((mid + half) / TICK) * TICK, TICK)
            frames.append(
                pd.DataFrame(
                    {
                        "expiry": DEMO_ASOF + pd.Timedelta(days=days),
                        "strike": K,
                        "call": call,
                        "bid": bid,
                        "ask": ask,
                        "volume": 0,
                        "open_interest": 0,
                        "last_trade": DEMO_ASOF,
                        "root": "SPXW",
                        "symbol": "",
                    }
                )
            )
    quotes = pd.concat(frames, ignore_index=True)
    return Snapshot(quotes=quotes, asof=DEMO_ASOF, spot=DEMO_SPOT)
