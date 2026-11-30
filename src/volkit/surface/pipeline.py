"""One call from an option chain snapshot to fitted, checked surfaces.

:func:`fit_snapshot` chains the surface steps:

1. :func:`volkit.surface.raw.raw_surface`: parity forwards, cleaning and
   Black-76 implied vols from mid prices;
2. bid and ask implied vols with the same forward and discount factor;
3. :func:`volkit.surface.svi.fit_svi_surface`: raw SVI per expiry;
4. :func:`volkit.surface.ssvi.fit_ssvi_surface`: the SSVI surface;
5. :func:`volkit.surface.svi.check_arbitrage` on both.
"""

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd

from volkit.iv import implied_vol
from volkit.surface.raw import raw_surface
from volkit.surface.ssvi import SSVIParams, fit_ssvi_surface
from volkit.surface.svi import check_arbitrage, fit_svi_surface
from volkit.surface.yahoo import Snapshot


@dataclass(frozen=True)
class SurfaceResult:
    """Fitted surfaces of one snapshot.

    Attributes:
        asof: time of the snapshot.
        spot: underlying price at ``asof``.
        raw: one row per kept quote (output of
            :func:`~volkit.surface.raw.raw_surface`) plus ``iv_bid`` and
            ``iv_ask`` (NaN where the price is outside the no-arbitrage
            bounds, e.g. a bid below intrinsic value).
        svi: raw SVI fit per expiry, with the arbitrage-check columns of
            :func:`~volkit.surface.svi.check_arbitrage`.
        ssvi_params: global SSVI parameters.
        ssvi: SSVI slices in raw SVI form, with the same check columns.
    """

    asof: pd.Timestamp
    spot: float
    raw: pd.DataFrame
    svi: pd.DataFrame
    ssvi_params: SSVIParams
    ssvi: pd.DataFrame


def quote_ivs(raw: pd.DataFrame, price_column: str) -> pd.Series:
    """Black-76 implied vol of each quote's ``price_column`` (e.g. bid or ask).

    Uses each quote's forward F and discount factor D through the BSM solver
    with S = F and r = q = -ln(D) / T, as in
    :func:`~volkit.surface.raw.raw_surface`. NaN where no implied vol exists.
    """
    T = raw["T"].to_numpy(dtype=float)
    rate = -np.log(raw["discount"].to_numpy(dtype=float)) / T
    iv = implied_vol(
        raw[price_column].to_numpy(dtype=float),
        raw["forward"].to_numpy(dtype=float),
        raw["strike"].to_numpy(dtype=float),
        T,
        rate,
        rate,
        raw["call"].to_numpy(dtype=bool),
    )
    return pd.Series(iv, index=raw.index, name=f"iv_{price_column}")


def fit_snapshot(
    snap: Snapshot, *, roots: Collection[str] | None = None
) -> SurfaceResult:
    """Raw surface, raw SVI and SSVI fits, and arbitrage checks of a snapshot.

    Args:
        snap: option chain snapshot.
        roots: passed to :func:`~volkit.surface.raw.raw_surface` (e.g.
            ``SPX_ROOTS``); None keeps every root.

    Returns:
        :class:`SurfaceResult`.
    """
    raw = raw_surface(snap.quotes, snap.asof, snap.spot, roots=roots)
    raw["iv_bid"] = quote_ivs(raw, "bid")
    raw["iv_ask"] = quote_ivs(raw, "ask")
    svi = fit_svi_surface(raw)
    params, ssvi = fit_ssvi_surface(raw, svi)
    return SurfaceResult(
        asof=snap.asof,
        spot=snap.spot,
        raw=raw,
        svi=check_arbitrage(svi),
        ssvi_params=params,
        ssvi=check_arbitrage(ssvi),
    )
