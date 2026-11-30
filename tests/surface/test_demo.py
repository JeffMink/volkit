"""Tests for the synthetic demo chain."""

import numpy as np
import pandas as pd

from volkit.iv import implied_vol
from volkit.pricing import vega
from volkit.surface.demo import (
    DEMO_ASOF,
    DEMO_DAYS,
    DEMO_DIVIDEND,
    DEMO_RATE,
    DEMO_SPOT,
    DEMO_SSVI,
    demo_atm_vol,
    synthetic_snapshot,
)
from volkit.surface.raw import QUOTE_COLUMNS
from volkit.surface.ssvi import ssvi_total_variance


def test_shape_and_columns() -> None:
    snap = synthetic_snapshot()
    q = snap.quotes
    assert set(QUOTE_COLUMNS) <= set(q.columns)
    assert snap.asof == DEMO_ASOF
    assert snap.spot == DEMO_SPOT
    assert q["expiry"].nunique() == len(DEMO_DAYS)
    # Every strike has a call and a put (needed for the parity forward).
    counts = q.groupby(["expiry", "strike"])["call"].agg(["sum", "size"])
    assert (counts["sum"] == 1).all() and (counts["size"] == 2).all()
    assert (q["strike"] % 5 == 0).all()
    assert (q["bid"] >= 0).all() and (q["ask"] > q["bid"]).all()
    for p in ("bid", "ask"):
        np.testing.assert_allclose(q[p] / 0.05, np.round(q[p] / 0.05), atol=1e-9)


def test_seed_is_reproducible() -> None:
    a, b = synthetic_snapshot(seed=3), synthetic_snapshot(seed=3)
    pd.testing.assert_frame_equal(a.quotes, b.quotes)
    assert not synthetic_snapshot(seed=4).quotes["bid"].equals(a.quotes["bid"])


def test_atm_theta_increasing() -> None:
    T = np.linspace(1e-3, 3.0, 3001)
    assert np.all(np.diff(demo_atm_vol(T) ** 2 * T) > 0)


def test_noiseless_mids_invert_to_the_model_smile() -> None:
    """Without noise, mid = BS price up to the 0.05 tick rounding of bid/ask."""
    q = synthetic_snapshot(noise=0.0).quotes
    T = (q["expiry"] - DEMO_ASOF).dt.total_seconds().to_numpy() / (365 * 86400)
    F = DEMO_SPOT * np.exp((DEMO_RATE - DEMO_DIVIDEND) * T)
    theta = demo_atm_vol(T) ** 2 * T
    iv_true = np.sqrt(
        ssvi_total_variance(np.log(q["strike"] / F), theta, DEMO_SSVI) / T
    )
    mid = 0.5 * (q["bid"] + q["ask"]).to_numpy()
    iv = implied_vol(
        mid,
        DEMO_SPOT,
        q["strike"].to_numpy(),
        T,
        DEMO_RATE,
        DEMO_DIVIDEND,
        q["call"].to_numpy(dtype=bool),
    )
    # Rounding bid and ask to the 0.05 tick moves the mid by at most 0.025.
    # By the mean value theorem |iv - iv_true| <= 0.025 / min vega on the
    # interval between them; vega is unimodal in sigma, so that minimum is at
    # an endpoint. Checked away from the floors bid >= 0, ask >= tick.
    K = q["strike"].to_numpy()
    v = np.fmin(
        vega(DEMO_SPOT, K, T, DEMO_RATE, iv, DEMO_DIVIDEND),
        vega(DEMO_SPOT, K, T, DEMO_RATE, iv_true, DEMO_DIVIDEND),
    )
    ok = (mid >= 1.0) & np.isfinite(iv) & (v > 1.0)
    assert ok.sum() > 1000
    assert np.all(np.abs(iv - iv_true)[ok] * v[ok] <= 0.025 * (1 + 1e-6))
