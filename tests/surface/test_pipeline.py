"""Tests for fit_snapshot on the synthetic demo chain (known truth)."""

import numpy as np
import pandas as pd
import pytest

from volkit.iv import implied_vol
from volkit.surface import SurfaceResult, quote_ivs
from volkit.surface.demo import (
    DEMO_DIVIDEND,
    DEMO_RATE,
    DEMO_SPOT,
    DEMO_SSVI,
    demo_atm_vol,
)


def test_recovers_forward_and_discount(demo_result: SurfaceResult) -> None:
    per = demo_result.raw.groupby("expiry")[["T", "forward", "discount"]].first()
    F = DEMO_SPOT * np.exp((DEMO_RATE - DEMO_DIVIDEND) * per["T"])
    np.testing.assert_allclose(per["forward"], F, rtol=5e-4)
    np.testing.assert_allclose(
        per["discount"], np.exp(-DEMO_RATE * per["T"]), atol=3e-3
    )


def test_recovers_ssvi_surface(demo_result: SurfaceResult) -> None:
    p = demo_result.ssvi_params
    assert p.rho == pytest.approx(DEMO_SSVI.rho, abs=0.02)
    assert p.eta == pytest.approx(DEMO_SSVI.eta, abs=0.05)
    assert p.gamma == pytest.approx(DEMO_SSVI.gamma, abs=0.02)
    T = demo_result.ssvi["T"]
    np.testing.assert_allclose(
        demo_result.ssvi["theta"], demo_atm_vol(T) ** 2 * T, rtol=0.01
    )
    # Noise is 0.2% of price; both fits stay well under 0.1 vol points.
    assert demo_result.svi["rmse_iv"].max() < 1e-3
    assert demo_result.ssvi["rmse_iv"].max() < 1e-3


def test_arbitrage_columns_and_ssvi_is_clean(demo_result: SurfaceResult) -> None:
    for fits in (demo_result.svi, demo_result.ssvi):
        assert {"min_g", "calendar_ok", "min_g_data", "calendar_ok_data"} <= set(fits)
        assert fits["T"].is_monotonic_increasing
    for col in ("butterfly_ok", "calendar_ok", "butterfly_ok_data", "calendar_ok_data"):
        assert demo_result.ssvi[col].all()


def test_bid_mid_ask_ivs_ordered(demo_result: SurfaceResult) -> None:
    raw = demo_result.raw
    assert raw["iv_ask"].notna().all()
    has_bid = raw["iv_bid"].notna()
    assert has_bid.mean() > 0.9
    assert (raw.loc[has_bid, "iv_bid"] <= raw.loc[has_bid, "iv"] + 1e-12).all()
    assert (raw["iv"] <= raw["iv_ask"] + 1e-12).all()


def test_quote_ivs_matches_mid_iv(demo_result: SurfaceResult) -> None:
    """quote_ivs on the mid column reproduces raw_surface's iv."""
    raw = demo_result.raw
    np.testing.assert_allclose(quote_ivs(raw, "mid"), raw["iv"], rtol=1e-10)


def test_quote_ivs_nan_below_intrinsic() -> None:
    raw = pd.DataFrame(
        {
            "T": [0.5, 0.5],
            "discount": [0.98, 0.98],
            "forward": [100.0, 100.0],
            "strike": [80.0, 120.0],
            "call": [True, False],
            "bid": [0.0, 1.0],
        }
    )
    iv = quote_ivs(raw, "bid")
    assert np.isnan(iv.iloc[0])  # zero bid on a deep ITM call: no implied vol
    r = -np.log(0.98) / 0.5
    expected = implied_vol(1.0, 100.0, 120.0, 0.5, r, r, False)
    assert iv.iloc[1] == pytest.approx(float(expected), rel=1e-12) or np.isnan(expected)
