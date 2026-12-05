# volkit

[![CI](https://github.com/JeffMink/volkit/actions/workflows/ci.yml/badge.svg)](https://github.com/JeffMink/volkit/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Option pricing and implied volatility surfaces in Python, from Black-Scholes
to an arbitrage-free SSVI surface fitted to real S&P 500 index options.

**Live demo:** [volkit on Streamlit Community Cloud](https://volkit-r7mi5yxahsqwsxtthgnltn.streamlit.app/)
(runs on a synthetic SPX-like chain; see [Data](#data)).

![SSVI implied volatility surface fitted to SPX options](docs/img/surface_3d.png)

## What it does

| Area | Methods |
| --- | --- |
| Pricing | Black-Scholes-Merton with dividend yield and closed-form Greeks; Monte Carlo with antithetic variates and a control variate; CRR binomial tree with American exercise |
| Implied vol | Vectorised Newton-Raphson with a bisection safeguard |
| Market data | SPX option chains from Yahoo Finance; forward and discount factor from put-call parity; quote cleaning |
| Surfaces | Raw SVI per expiry (quasi-explicit fit); SSVI surface (Gatheral-Jacquier power law); butterfly and calendar arbitrage checks |
| Visuals | plotly figures and a Streamlit app |

The maths behind each method, with derivations, is in
[docs/theory.md](docs/theory.md).

## Results on SPX

Snapshot of `^SPX` options taken during market hours on 2026-11-30 at
11:13 ET (spot 7338.72). After cleaning: 9,375 out-of-the-money quotes over
49 expiries, from 7 days to 5 years.

| | Raw SVI (per expiry) | SSVI (one surface) |
| --- | --- | --- |
| Parameters | 5 per expiry | 3 + ATM variance curve |
| IV RMSE, median over expiries | 0.44 vol points | 2.57 vol points |
| IV RMSE, worst expiry | 1.29 | 4.87 |
| Calendar violations on the quoted range | 17 expiries | 0 |
| Butterfly violations on the quoted range | 0 | 0 |
| Butterfly / calendar violations on a wide grid k in [-1.5, 1.5] | 45 / 30 | 0 / 0 |

Fitted SSVI: rho = -0.614, eta = 1.239, gamma = 0.5.

This is the main trade-off in the project. Raw SVI fits every smile closely but
says nothing about how slices relate, so neighbouring expiries cross (calendar
arbitrage) and extrapolated wings imply negative densities. SSVI is free of
static arbitrage by construction, but with three parameters it is too stiff for
SPX's steep short-dated skew: both of its no-arbitrage bounds are active at the
optimum, and the error is largest at the short end.

![30-day smile: market quotes with raw SVI and SSVI](docs/img/smile.png)

| Fit error per expiry | Arbitrage diagnostics |
| --- | --- |
| ![IV RMSE per expiry](docs/img/fit_quality.png) | ![Butterfly g(k) and calendar gaps](docs/img/arbitrage.png) |

![ATM total variance and ATM vol term structure](docs/img/term_structure.png)

## Validation

Every numerical method is tested against a closed form or a published value
(`uv run pytest`, 263 tests):

- **Black-Scholes:** Hull's textbook example; put-call parity on 10,000 random
  points; Greeks against central finite differences (largest gap about 1e-6);
  the Black-Scholes PDE.
- **Implied vol:** round trip on an 8,200-point grid per option type.
- **Monte Carlo:** within 4 standard errors of Black-Scholes in every case;
  stderr halves when paths are quadrupled. At the money with 100,000 paths the
  stderr falls from 0.0465 (plain) to 0.0086 (antithetic + control variate).
- **Binomial tree:** error times n stays below 3 for n = 100 to 1,600;
  American put matches Hull's published tree values (4.49, 4.263, 4.272, 4.278
  for 5 to 100 steps).
- **Forwards and IV surface:** synthetic chains of exact prices recover the
  forward and discount factor to about 1e-12 and a known smile to 1e-8.
- **SVI / SSVI:** exact recovery of known parameters to 1e-6; the density
  function g(k) agrees with a finite-difference Breeden-Litzenberger density
  to 1e-5; SSVI on the no-arbitrage boundary passes both arbitrage checks.
- **Figures and app:** every figure plots the library's own numbers; the
  Streamlit app runs end to end in a headless test.

![Monte Carlo convergence with and without variance reduction](docs/img/mc_convergence.png)

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/JeffMink/volkit.git
cd volkit
uv sync                          # library
uv sync --extra app --extra data # plus the Streamlit app and Yahoo download
```

## Quickstart

```python
import numpy as np
from volkit.iv import implied_vol
from volkit.pricing import binomial_price, bs_price, mc_price

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

bs_price(S, K, T, r, sigma)  # 10.4506
mc_price(S, K, T, r, sigma, seed=0)  # MCResult(price, stderr, n_paths)
binomial_price(S, K, T, r, sigma, call=False, american=True, n_steps=1000)

strikes = np.array([80.0, 100.0, 120.0])
prices = bs_price(S, strikes, T, r, sigma)  # vectorised
implied_vol(prices, S, strikes, T, r)  # array([0.2, 0.2, 0.2])
```

Fit a surface and plot a smile:

```python
from volkit.surface import fit_snapshot, load_snapshot, SPX_ROOTS
from volkit.surface.demo import synthetic_snapshot
from volkit.viz import smile_figure

result = fit_snapshot(synthetic_snapshot(seed=0))
# or, with a saved SPX snapshot:
# result = fit_snapshot(load_snapshot("data/raw/spx_20261130_1113.csv"), roots=SPX_ROOTS)

result.ssvi_params  # SSVIParams(rho, eta, gamma)
result.svi[["expiry", "rmse_iv"]]  # raw SVI fit per expiry
smile_figure(result, result.svi["expiry"].iloc[3]).show()
```

## App

```bash
uv sync --extra app
uv run streamlit run app/streamlit_app.py
```

Tabs: 3D surface and term structure, smiles per expiry, fit and arbitrage
diagnostics, and a pricer comparison (Monte Carlo and tree against
Black-Scholes, American against European).

## Data

Option chains come from Yahoo Finance through `yfinance`
(`uv run python scripts/fetch_snapshot.py`) and are saved as CSV in
`data/raw/`. That folder is gitignored: market data is not redistributed, so
the deployed app and the tests use a synthetic SPX-like chain generated from
known parameters instead. Fetch during the regular session: outside it,
Yahoo's spot and option quotes are out of sync (see
[docs/PROGRESS.md](docs/PROGRESS.md)).

volkit uses SPX (European exercise), so Black-Scholes implied vols are exact.
The forward and discount factor are inferred from put-call parity per expiry,
not taken from external rates.

## Project layout

```
src/volkit/pricing/   Black-Scholes, Greeks, Monte Carlo, binomial tree
src/volkit/iv/        implied vol solver
src/volkit/surface/   market data, forwards, cleaning, SVI, SSVI, arbitrage checks
src/volkit/viz/       plotly figures
app/                  Streamlit app
tests/                pytest, mirrors src/
docs/                 theory.md (derivations), PROGRESS.md (log and decisions)
```

## Development

```bash
uv run pytest                          # tests
uv run ruff check . && uv run mypy     # lint and types
uv run ruff format .                   # format
```

## Possible extensions

- eSSVI (correlation depending on maturity) or SSVI as a calendar floor for
  raw SVI slices, to close the fit gap at the short end.
- Vega- or spread-weighted fits.
- Jäckel's "Let's Be Rational" for implied vol.

## References

- J. Gatheral (2004), "A parsimonious arbitrage-free implied volatility
  parameterization", Global Derivatives & Risk Management, Madrid.
- J. Gatheral and A. Jacquier, "Arbitrage-free SVI volatility surfaces",
  *Quantitative Finance* 14(1), 2014.
- Zeliade Systems, "Quasi-explicit calibration of Gatheral's SVI model", 2009.
- J. Hull, *Options, Futures, and Other Derivatives*, Pearson.

Full list in [docs/theory.md](docs/theory.md#references).

## License

MIT, see [LICENSE](LICENSE).
