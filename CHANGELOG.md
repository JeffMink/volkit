# Changelog

All notable changes to volkit are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-05

First release.

### Added

- **Pricing** (`volkit.pricing`): vectorised Black-Scholes-Merton with a
  continuous dividend yield and closed-form Greeks (delta, gamma, vega, theta,
  rho); European Monte Carlo with exact lognormal sampling, antithetic
  variates and a control variate; CRR binomial tree with European and
  American exercise.
- **Implied volatility** (`volkit.iv`): vectorised Newton-Raphson with a
  bisection safeguard; NaN outside the no-arbitrage bounds.
- **Market data** (`volkit.surface`): Yahoo Finance option chains (optional
  `data` extra), CSV snapshots, OCC symbol parsing with SPX AM and PM
  settlement times, forward and discount factor per expiry from put-call
  parity, quote cleaning and a raw implied vol surface in (k, w)
  coordinates.
- **Surfaces**: raw SVI per expiry with a quasi-explicit fit; SSVI surface
  with a power-law phi and an isotonic ATM variance curve; butterfly
  (Gatheral-Jacquier g(k)) and calendar arbitrage checks; `fit_snapshot`
  pipeline from a snapshot to fitted surfaces.
- **Synthetic demo**: an SPX-like option chain generated from known
  parameters, for tests and the deployed app.
- **Visuals** (`volkit.viz`): plotly figures for smiles, the 3D surface, the
  ATM term structure, fit quality, arbitrage diagnostics and pricer
  convergence.
- **App**: Streamlit app (optional `app` extra) with surface, smile,
  diagnostics and pricer tabs; configured for Streamlit Community Cloud.
- **Docs**: derivations in `docs/theory.md`; README with results on SPX.

[1.0.0]: https://github.com/JeffMink/volkit/releases/tag/v1.0.0
