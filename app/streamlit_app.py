"""volkit Streamlit app: implied volatility surfaces and pricer comparisons.

Run with:
    uv sync --extra app            (add --extra data for live Yahoo fetch)
    uv run streamlit run app/streamlit_app.py

Data sources: CSV snapshots in data/raw/ (or $VOLKIT_DATA_DIR), a built-in
synthetic demo surface, and, if yfinance is installed, a live Yahoo fetch
that is saved to the data folder first.
"""

import importlib.util
import os
from pathlib import Path

import streamlit as st

from volkit.surface import SPX_ROOTS, SurfaceResult, fit_snapshot, load_snapshot
from volkit.surface.demo import synthetic_snapshot
from volkit.viz import (
    american_european_figure,
    arbitrage_figure,
    fit_quality_figure,
    mc_convergence_figure,
    smile_figure,
    surface_3d_figure,
    term_structure_figure,
    tree_convergence_figure,
)

DEMO = "Synthetic demo"
LOCAL = "Local snapshot"
LIVE = "Fetch live from Yahoo"
REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("VOLKIT_DATA_DIR", REPO / "data" / "raw"))
HAS_YFINANCE = importlib.util.find_spec("yfinance") is not None


@st.cache_data(show_spinner="Fitting raw SVI and SSVI...")
def fit_file(path: str) -> SurfaceResult:
    """Fit a saved snapshot; SPX files keep only the SPX and SPXW roots."""
    roots = SPX_ROOTS if Path(path).name.lower().startswith("spx") else None
    return fit_snapshot(load_snapshot(path), roots=roots)


@st.cache_data(show_spinner="Fitting the synthetic demo surface...")
def fit_demo(seed: int) -> SurfaceResult:
    return fit_snapshot(synthetic_snapshot(seed))


def fetch_live(ticker: str) -> Path:
    from volkit.surface.yahoo import fetch_yahoo_chain, save_snapshot

    snap = fetch_yahoo_chain(ticker)
    path = DATA_DIR / f"{ticker.lstrip('^').lower()}_{snap.asof:%Y%m%d_%H%M}.csv"
    save_snapshot(snap, path)
    return path


def sidebar_source() -> tuple[SurfaceResult, str]:
    """Data-source controls; returns the fitted result and a label."""
    st.sidebar.header("Data")
    files = sorted(DATA_DIR.glob("*.csv"), reverse=True) if DATA_DIR.is_dir() else []
    options = ([LOCAL] if files else []) + [DEMO] + ([LIVE] if HAS_YFINANCE else [])
    source = st.sidebar.radio("Source", options)
    if not HAS_YFINANCE:
        st.sidebar.caption("Live fetch needs the data extra: `uv sync --extra data`.")

    if source == LOCAL:
        name = st.sidebar.selectbox("Snapshot", [f.name for f in files])
        return fit_file(str(DATA_DIR / name)), name
    if source == LIVE:
        ticker = st.sidebar.text_input("Ticker", "^SPX")
        if st.sidebar.button("Fetch and save snapshot"):
            with st.spinner(f"Downloading {ticker} from Yahoo (about a minute)..."):
                path = fetch_live(ticker)
            st.sidebar.success(f"Saved {path.name}; pick it under {LOCAL}.")
            return fit_file(str(path)), path.name
        st.info("Press 'Fetch and save snapshot'. Showing the demo meanwhile.")
    seed = int(st.sidebar.number_input("Demo noise seed", 0, 10_000, 0))
    return fit_demo(seed), "synthetic demo (not market data)"


def surface_tabs(result: SurfaceResult, label: str) -> None:
    p = result.ssvi_params
    cols = st.columns(5)
    cols[0].metric("Spot", f"{result.spot:,.0f}")
    cols[1].metric("Quotes", f"{len(result.raw):,}")
    cols[2].metric("Expiries", f"{len(result.svi)}")
    for col, name, fits in (
        (cols[3], "SVI", result.svi),
        (cols[4], "SSVI", result.ssvi),
    ):
        col.metric(f"Median RMSE {name}", f"{100 * fits['rmse_iv'].median():.2f}")
    st.caption(
        f"Source: {label}, as of {result.asof:%Y-%m-%d %H:%M %Z}, "
        f"spot {result.spot:,.2f}. "
        f"SSVI: rho = {p.rho:.3f}, eta = {p.eta:.3f}, gamma = {p.gamma:.3f}. "
        "RMSE is the median over expiries of the IV RMSE, in vol points."
    )

    surf, smiles, quality = st.tabs(["Surface", "Smiles", "Fit & arbitrage"])
    with surf:
        st.plotly_chart(surface_3d_figure(result))
        st.plotly_chart(term_structure_figure(result))
    with smiles:
        expiries = list(result.svi["expiry"])
        labels = [f"{e:%Y-%m-%d %H:%M}" for e in expiries]
        i = st.selectbox(
            "Expiry", range(len(expiries)), format_func=lambda j: labels[j]
        )
        st.plotly_chart(smile_figure(result, expiries[i]))
    with quality:
        st.plotly_chart(fit_quality_figure(result))
        st.plotly_chart(arbitrage_figure(result))
        svi_bad = int((~result.svi["calendar_ok_data"]).sum())
        ssvi_bad = int((~result.ssvi["calendar_ok_data"]).sum())
        st.caption(
            f"Calendar violations on the quoted range: raw SVI {svi_bad}, "
            f"SSVI {ssvi_bad}."
        )


def pricer_tab() -> None:
    st.write("Monte Carlo and the CRR tree against Black-Scholes.")
    c = st.columns(6)
    S = c[0].number_input("Spot S", 1.0, 1e6, 100.0)
    K = c[1].number_input("Strike K", 1.0, 1e6, 100.0)
    T = c[2].number_input("Maturity T (years)", 0.01, 10.0, 1.0)
    r = c[3].number_input("Rate r", -0.05, 0.3, 0.05, format="%.4f")
    q = c[4].number_input("Dividend yield q", 0.0, 0.3, 0.0, format="%.4f")
    sigma = c[5].number_input("Vol sigma", 0.01, 3.0, 0.2)
    call = st.radio("Option", ["call", "put"], horizontal=True) == "call"
    st.plotly_chart(mc_convergence_figure(S, K, T, r, sigma, q, call))
    st.plotly_chart(tree_convergence_figure(S, K, T, r, sigma, q, call))
    st.plotly_chart(american_european_figure(K, T, r, sigma, q))


def main() -> None:
    st.set_page_config(page_title="volkit", layout="wide")
    st.title("volkit: implied volatility surfaces")
    surface, pricers = st.tabs(["Volatility surface", "Pricers"])
    with surface:
        result, label = sidebar_source()
        surface_tabs(result, label)
    with pricers:
        pricer_tab()


main()
