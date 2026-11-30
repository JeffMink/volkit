"""Plotly figures comparing the pricers with Black-Scholes.

Every function returns a ``plotly.graph_objects.Figure``.
"""

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from volkit.pricing import binomial_price, bs_price, mc_price

MC_PATHS = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000)
TREE_STEPS = (10, 20, 50, 100, 200, 500, 1_000, 2_000)
LEGEND = {"orientation": "h", "y": -0.2}


def mc_convergence_figure(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    call: bool = True,
    n_paths: Sequence[int] = MC_PATHS,
    seed: int = 0,
) -> go.Figure:
    """Monte Carlo price with a +/- 2 stderr band against the BS price.

    Two estimators for each number of paths n: plain Monte Carlo, and
    antithetic variates with the control variate e^{-rT} S_T. The band
    shrinks like 1 / sqrt(n); variance reduction narrows it at every n.
    """
    bs = float(bs_price(S, K, T, r, sigma, q, call))
    n = np.asarray(n_paths, dtype=int)
    fig = go.Figure()
    for reduce, name, color in (
        (False, "plain", "#ff7f0e"),
        (True, "antithetic + control variate", "#2ca02c"),
    ):
        res = [
            mc_price(S, K, T, r, sigma, q, call, int(m), reduce, reduce, seed=seed + i)
            for i, m in enumerate(n)
        ]
        price = np.array([x.price for x in res])
        se = np.array([x.stderr for x in res])
        fig.add_trace(
            go.Scatter(
                x=n,
                y=price,
                mode="lines+markers",
                name=f"MC {name}",
                line={"color": color},
                error_y={"type": "data", "array": 2 * se, "thickness": 1},
            )
        )
    fig.add_hline(
        y=bs,
        line={"color": "#8c8c8c", "dash": "dash"},
        annotation_text=f"Black-Scholes {bs:.4f}",
    )
    fig.update_layout(
        title="Monte Carlo convergence (bars: +/- 2 standard errors)",
        xaxis={"type": "log", "title": "number of paths"},
        yaxis_title="price",
        legend=LEGEND,
    )
    return fig


def tree_convergence_figure(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    call: bool = True,
    n_steps: Sequence[int] = TREE_STEPS,
) -> go.Figure:
    """CRR tree error |tree - BS| against the number of steps, log-log.

    The European CRR error is O(1/n) (with oscillation in n); the dashed
    guide line is c / n with c the median of n |error|.
    """
    bs = float(bs_price(S, K, T, r, sigma, q, call))
    n = np.asarray(n_steps, dtype=int)
    err = np.array(
        [abs(binomial_price(S, K, T, r, sigma, q, call, int(m)) - bs) for m in n]
    )
    c = float(np.median(n * err))
    fig = go.Figure(
        [
            go.Scatter(x=n, y=err, mode="lines+markers", name="|tree - BS|"),
            go.Scatter(
                x=n,
                y=c / n,
                mode="lines",
                name=f"{c:.3g} / n",
                line={"dash": "dash", "color": "#999999"},
            ),
        ]
    )
    fig.update_layout(
        title="Binomial tree convergence (European)",
        xaxis={"type": "log", "title": "steps n"},
        yaxis={"type": "log", "title": "absolute error"},
        legend=LEGEND,
    )
    return fig


def american_european_figure(
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    S_range: tuple[float, float] | None = None,
    n_points: int = 41,
    n_steps: int = 500,
) -> go.Figure:
    """American put (CRR tree) and European put (BS) against spot.

    Also shows intrinsic value max(K - S, 0) and the early-exercise premium
    American - European. The American put touches intrinsic value below the
    exercise boundary; the European put can fall below it.
    """
    lo, hi = S_range if S_range is not None else (0.5 * K, 1.5 * K)
    S = np.linspace(lo, hi, n_points)
    euro = bs_price(S, K, T, r, sigma, q, False)
    amer = np.array(
        [binomial_price(float(s), K, T, r, sigma, q, False, n_steps, True) for s in S]
    )
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=("Put value", "Early-exercise premium"),
    )
    fig.add_trace(go.Scatter(x=S, y=amer, name=f"American (tree, n={n_steps})"), 1, 1)
    fig.add_trace(go.Scatter(x=S, y=euro, name="European (BS)"), 1, 1)
    fig.add_trace(
        go.Scatter(
            x=S,
            y=np.maximum(K - S, 0.0),
            name="intrinsic max(K - S, 0)",
            line={"dash": "dot", "color": "#999999"},
        ),
        1,
        1,
    )
    fig.add_trace(
        go.Scatter(x=S, y=amer - euro, name="American - European", showlegend=False),
        2,
        1,
    )
    fig.update_xaxes(title_text="spot S", row=2, col=1)
    fig.update_layout(title="American vs European put", legend=LEGEND)
    return fig
