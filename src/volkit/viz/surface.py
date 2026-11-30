"""Plotly figures of fitted implied volatility surfaces.

Every function takes a :class:`volkit.surface.pipeline.SurfaceResult` and
returns a ``plotly.graph_objects.Figure``. Implied vols are plotted in
percent; the model curves are sigma(k) = sqrt(w(k) / T).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from volkit.surface.pipeline import SurfaceResult
from volkit.surface.svi import params_from_row, svi_total_variance

FloatArray = NDArray[np.float64]

SVI_COLOR = "#1f77b4"
SSVI_COLOR = "#d62728"
MARKET_COLOR = "#8c8c8c"  # mid grey: readable on light and dark themes
LEGEND = {"orientation": "h", "y": -0.2}


def _row(fits: pd.DataFrame, expiry: object) -> pd.Series:
    rows = fits.loc[fits["expiry"] == expiry]
    if rows.empty:
        raise KeyError(f"no fit for expiry {expiry}")
    return rows.iloc[0]


def model_iv(row: pd.Series, k: FloatArray) -> FloatArray:
    """Implied vol sqrt(w(k) / T) of one fitted slice (raw SVI form)."""
    w = svi_total_variance(k, params_from_row(row))
    out: FloatArray = np.sqrt(np.maximum(w, 0.0) / float(row["T"]))
    return out


def _days(T: pd.Series) -> FloatArray:
    out: FloatArray = T.to_numpy(dtype=float) * 365.0
    return out


def _label(expiry: object) -> str:
    return pd.Timestamp(expiry).strftime("%Y-%m-%d %H:%M")  # type: ignore[arg-type]


def smile_figure(result: SurfaceResult, expiry: object, n_k: int = 201) -> go.Figure:
    """Market smile of one expiry with the raw SVI and SSVI fits.

    Market points are mid implied vols, with error bars from the bid and ask
    implied vols (no lower bar where the bid has no implied vol). Model
    curves are drawn on the quoted k range widened by 10% on each side.
    """
    q = result.raw.loc[result.raw["expiry"] == expiry]
    if q.empty:
        raise KeyError(f"no quotes for expiry {expiry}")
    svi, ssvi = _row(result.svi, expiry), _row(result.ssvi, expiry)
    lo, hi = float(q["k"].min()), float(q["k"].max())
    pad = 0.1 * (hi - lo)
    k = np.linspace(lo - pad, hi + pad, n_k)

    fig = go.Figure()
    for is_call, name, symbol in ((False, "puts", "circle"), (True, "calls", "square")):
        g = q.loc[q["call"] == is_call]
        if g.empty:
            continue
        iv = g["iv"].to_numpy(dtype=float)
        up = g["iv_ask"].to_numpy(dtype=float) - iv
        down = np.nan_to_num(iv - g["iv_bid"].to_numpy(dtype=float), nan=0.0)
        fig.add_trace(
            go.Scatter(
                x=g["k"],
                y=100 * iv,
                mode="markers",
                name=f"market {name} (mid, bid-ask)",
                marker={"color": MARKET_COLOR, "symbol": symbol, "size": 6},
                error_y={
                    "type": "data",
                    "array": 100 * np.nan_to_num(up, nan=0.0),
                    "arrayminus": 100 * down,
                    "thickness": 1,
                    "width": 0,
                },
                customdata=g["strike"],
                hovertemplate="K=%{customdata}<br>k=%{x:.3f}<br>iv=%{y:.2f}%",
            )
        )
    for row, name, color in ((svi, "raw SVI", SVI_COLOR), (ssvi, "SSVI", SSVI_COLOR)):
        fig.add_trace(
            go.Scatter(
                x=k,
                y=100 * model_iv(row, k),
                mode="lines",
                name=f"{name} (IV RMSE {100 * row['rmse_iv']:.2f})",
                line={"color": color},
            )
        )
    fig.add_vline(x=0.0, line={"dash": "dot", "color": "#999999"})
    fig.update_layout(
        title=f"Smile, expiry {_label(expiry)} ({365 * float(svi['T']):.0f} days)",
        xaxis_title="log-moneyness k = ln(K / F)",
        yaxis_title="implied vol (%)",
        legend=LEGEND,
    )
    return fig


def surface_3d_figure(
    result: SurfaceResult, n_k: int = 61, show_market: bool = True
) -> go.Figure:
    """SSVI implied vol surface over (k, T), with market mid vols as points.

    The k grid spans all quoted ranges; each expiry's row is drawn only on its
    own quoted range [k_min, k_max] (NaN elsewhere), so the plot shows no
    extrapolated wings. Rows are the fitted expiries.
    """
    fits = result.ssvi
    k = np.linspace(float(fits["k_min"].min()), float(fits["k_max"].max()), n_k)
    days = _days(fits["T"])
    z = np.vstack(
        [
            np.where(
                (k >= row["k_min"]) & (k <= row["k_max"]),
                100 * model_iv(row, k),
                np.nan,
            )
            for _, row in fits.iterrows()
        ]
    )

    fig = go.Figure(
        go.Surface(
            x=k,
            y=days,
            z=z,
            colorscale="Viridis",
            colorbar={"title": "IV (%)"},
            name="SSVI",
            hovertemplate="k=%{x:.3f}<br>days=%{y:.0f}<br>iv=%{z:.2f}%",
        )
    )
    if show_market:
        q = result.raw
        fig.add_trace(
            go.Scatter3d(
                x=q["k"],
                y=365 * q["T"],
                z=100 * q["iv"],
                mode="markers",
                marker={"size": 2, "color": MARKET_COLOR},
                name="market mid",
            )
        )
    fig.update_layout(
        title="SSVI implied volatility surface",
        scene={
            "xaxis_title": "k = ln(K / F)",
            "yaxis_title": "days to expiry",
            "zaxis_title": "implied vol (%)",
        },
    )
    return fig


def term_structure_figure(result: SurfaceResult) -> go.Figure:
    """ATM total variance theta_T and ATM vol sqrt(theta_T / T) against T.

    Shows theta from the raw SVI fits at k = 0 and after the isotonic step
    used by SSVI.
    """
    fits = result.ssvi
    days = _days(fits["T"])
    T = fits["T"].to_numpy(dtype=float)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("ATM total variance theta", "ATM implied vol"),
    )
    for col, raw_y, iso_y in (
        (1, fits["theta_raw"], fits["theta"]),
        (2, 100 * np.sqrt(fits["theta_raw"] / T), 100 * np.sqrt(fits["theta"] / T)),
    ):
        fig.add_trace(
            go.Scatter(
                x=days,
                y=raw_y,
                mode="markers",
                name="raw SVI at k = 0",
                marker={"color": SVI_COLOR},
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=days,
                y=iso_y,
                mode="lines",
                name="isotonic (used by SSVI)",
                line={"color": SSVI_COLOR},
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )
    fig.update_xaxes(title_text="days to expiry")
    fig.update_yaxes(title_text="theta = w(0)", row=1, col=1)
    fig.update_yaxes(title_text="vol (%)", row=1, col=2)
    fig.update_layout(title="ATM term structure", legend=LEGEND)
    return fig


def fit_quality_figure(result: SurfaceResult) -> go.Figure:
    """IV RMSE per expiry (vol points) of raw SVI and SSVI."""
    fig = go.Figure()
    for fits, name, color in (
        (result.svi, "raw SVI", SVI_COLOR),
        (result.ssvi, "SSVI", SSVI_COLOR),
    ):
        fig.add_trace(
            go.Scatter(
                x=_days(fits["T"]),
                y=100 * fits["rmse_iv"],
                mode="lines+markers",
                name=f"{name} (median {100 * fits['rmse_iv'].median():.2f})",
                line={"color": color},
                customdata=[_label(e) for e in fits["expiry"]],
                hovertemplate="%{customdata}<br>RMSE %{y:.2f} vol pts",
            )
        )
    fig.update_layout(
        title="Fit error per expiry",
        xaxis_title="days to expiry",
        yaxis_title="IV RMSE (vol points)",
        legend=LEGEND,
    )
    return fig


def arbitrage_figure(result: SurfaceResult) -> go.Figure:
    """Butterfly and calendar diagnostics per expiry, raw SVI and SSVI.

    Top: min of g(k) per expiry (negative means butterfly arbitrage). Bottom:
    min over k of w_T(k) - w_prev(k) (negative means calendar arbitrage).
    Each on the quoted range (solid) and the wide grid k in [-1.5, 1.5]
    (dotted). Where w <= 0 on the wide grid, g is -inf and is not drawn.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("min g(k): butterfly", "min calendar gap in w"),
    )
    for fits, name, color in (
        (result.svi, "raw SVI", SVI_COLOR),
        (result.ssvi, "SSVI", SSVI_COLOR),
    ):
        days = _days(fits["T"])
        grids = (("_data", "quoted range", "solid"), ("", "wide", "dot"))
        for sfx, label, dash in grids:
            for r, col in ((1, "min_g"), (2, "calendar_gap")):
                y = fits[col + sfx].to_numpy(dtype=float)
                fig.add_trace(
                    go.Scatter(
                        x=days,
                        y=np.where(np.isfinite(y), y, np.nan),
                        mode="lines+markers",
                        name=f"{name}, {label}",
                        line={"color": color, "dash": dash},
                        legendgroup=f"{name}{sfx}",
                        showlegend=r == 1,
                    ),
                    row=r,
                    col=1,
                )
    for r in (1, 2):
        fig.add_hline(y=0.0, line={"color": "#8c8c8c", "width": 1}, row=r, col=1)
    fig.update_xaxes(title_text="days to expiry", row=2, col=1)
    fig.update_layout(title="Static-arbitrage checks", legend=LEGEND)
    return fig
