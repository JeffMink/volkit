"""Surface figures plot the library's numbers."""

from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from volkit.surface import SurfaceResult, params_from_row, svi_total_variance
from volkit.viz import (
    arbitrage_figure,
    fit_quality_figure,
    model_iv,
    smile_figure,
    surface_3d_figure,
    term_structure_figure,
)


def _trace(fig: go.Figure, prefix: str) -> Any:
    matches = [t for t in fig.data if t.name and t.name.startswith(prefix)]
    assert len(matches) == 1, [t.name for t in fig.data]
    return matches[0]


def test_model_iv_is_sqrt_w_over_T(demo_result: SurfaceResult) -> None:
    row = demo_result.svi.iloc[3]
    k = np.linspace(-0.3, 0.2, 11)
    w = svi_total_variance(k, params_from_row(row))
    np.testing.assert_allclose(model_iv(row, k), np.sqrt(w / row["T"]), rtol=1e-15)


def test_smile_figure(demo_result: SurfaceResult) -> None:
    expiry = demo_result.svi["expiry"].iloc[4]
    fig = smile_figure(demo_result, expiry)
    for name, fits in (("raw SVI", demo_result.svi), ("SSVI", demo_result.ssvi)):
        t = _trace(fig, name)
        row = fits.loc[fits["expiry"] == expiry].iloc[0]
        np.testing.assert_allclose(
            t.y, 100 * model_iv(row, np.asarray(t.x)), rtol=1e-12
        )
    q = demo_result.raw.loc[demo_result.raw["expiry"] == expiry]
    puts = q.loc[~q["call"]]
    t = _trace(fig, "market puts")
    np.testing.assert_allclose(t.y, 100 * puts["iv"], rtol=1e-12)
    np.testing.assert_allclose(t.error_y.array, 100 * (puts["iv_ask"] - puts["iv"]))
    with pytest.raises(KeyError):
        smile_figure(demo_result, "not an expiry")


def test_surface_3d_figure(demo_result: SurfaceResult) -> None:
    fig = surface_3d_figure(demo_result, n_k=21)
    surf = fig.data[0]
    assert isinstance(surf, go.Surface)
    z = np.asarray(surf.z)
    assert z.shape == (len(demo_result.ssvi), 21)
    k = np.asarray(surf.x)
    for i, (_, row) in enumerate(demo_result.ssvi.iterrows()):
        inside = (k >= row["k_min"]) & (k <= row["k_max"])
        assert inside.any() and np.isnan(z[i, ~inside]).all()
        np.testing.assert_allclose(
            z[i, inside], 100 * model_iv(row, k[inside]), rtol=1e-12
        )
    np.testing.assert_allclose(surf.y, 365 * demo_result.ssvi["T"])


def test_term_structure_figure(demo_result: SurfaceResult) -> None:
    fig = term_structure_figure(demo_result)
    fits = demo_result.ssvi
    iso = [t for t in fig.data if t.name.startswith("isotonic")]
    np.testing.assert_allclose(iso[0].y, fits["theta"])
    np.testing.assert_allclose(iso[1].y, 100 * np.sqrt(fits["theta"] / fits["T"]))


def test_fit_quality_figure(demo_result: SurfaceResult) -> None:
    fig = fit_quality_figure(demo_result)
    np.testing.assert_allclose(_trace(fig, "SSVI").y, 100 * demo_result.ssvi["rmse_iv"])
    np.testing.assert_allclose(
        _trace(fig, "raw SVI").y, 100 * demo_result.svi["rmse_iv"]
    )


def test_arbitrage_figure(demo_result: SurfaceResult) -> None:
    fig = arbitrage_figure(demo_result)
    assert len(fig.data) == 8  # 2 models x 2 grids x (g, calendar)
    t = next(t for t in fig.data if t.name == "SSVI, quoted range")
    np.testing.assert_allclose(t.y, demo_result.ssvi["min_g_data"])
