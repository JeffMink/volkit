# Progress

## Status
Sessions 0-6 are merged (session 6 in PR #9). The app is live at
https://volkit-r7mi5yxahsqwsxtthgnltn.streamlit.app/ (synthetic demo).
v1.0.0 is tagged and released on GitHub (2026-12-05).

## Checklist
- [x] 0 Setup (repo, CI, CLAUDE.md)
- [x] 1 Black-Scholes, Greeks, IV solver
- [x] 2 Monte Carlo and binomial tree (+ American exercise)
- [x] 3 Market data and raw IV surface
- [x] 4 SVI fitting and arbitrage checks
- [x] 4b SSVI surface fit
- [x] 5 Plotly visuals and Streamlit app
- [x] 6 README, deploy, v1.0

## Done
- Session 0: GitHub repo `JeffMink/volkit`; uv library layout under
  `src/volkit/` with empty `pricing`, `iv`, `surface`, `viz` subpackages;
  ruff, mypy and pytest configured in `pyproject.toml`; GitHub Actions CI
  (`.github/workflows/ci.yml`); short README; MIT license; `docs/theory.md`
  stub. Merged in PR #1.
- Session 1:
  - `volkit.pricing.bs_price`: Black-Scholes-Merton with dividend yield q,
    vectorised with numpy broadcasting, mixed calls and puts in one call.
  - `volkit.pricing` Greeks: delta, gamma, vega, theta, rho (closed form).
  - `volkit.iv.implied_vol`: vectorised Newton-Raphson with bisection
    fallback, NaN outside the no-arbitrage bounds.
  - Tests: Hull textbook example (call 4.7594, put 0.8086 vs 4.76 / 0.81),
    put-call parity on 10,000 random points, vol limits, Greeks against
    central finite differences (largest gap about 1e-6), Black-Scholes PDE
    identity, IV round trip on an 8,200-point grid per option type.
  - `docs/theory.md`: Black-Scholes, Greeks and implied volatility sections.
- Session 2:
  - `volkit.pricing.mc_price`: European Monte Carlo with exact one-step
    lognormal sampling, antithetic variates and a control variate
    (Y = e^{-rT} S_T, known mean S e^{-qT}); returns `MCResult(price, stderr,
    n_paths)`.
  - `volkit.pricing.binomial_price`: CRR tree, European or American, O(n)
    memory backward induction.
  - Tests: MC within 4 standard errors of Black-Scholes on 5 cases x calls/puts
    x all variance-reduction settings; stderr ratio about 2 when n is
    quadrupled; each technique lowers stderr. ATM call, 100,000 paths,
    seed 4: stderr 0.0465 plain, 0.0327 antithetic, 0.0177 control variate,
    0.0086 both. Tree: matches an independent loop-based tree; n * |error vs
    BS| < 3 for n = 100..1600 (observed up to about 2); ATM error halves when
    n doubles; exact put-call parity; American call = European when q = 0;
    American put >= European and >= intrinsic; deep ITM American put = K - S;
    American call > European with q > 0; Hull reference American put
    (RMFI 4th ed., Appendix F, Figure F.1): 4.49 / 4.263 / 4.272 / 4.278
    for 5 / 30 / 50 / 100 steps, all matched to the printed digits.
  - `docs/theory.md`: Monte Carlo and binomial tree sections, with American
    exercise.
- Session 3:
  - `volkit.surface.forward`: `implied_forward` (OLS of C - P on K over the
    20 strikes nearest spot: D = -slope, F = -intercept / slope),
    `implied_forward_given_discount` (F = mean of K + (C - P) / D) and
    `fit_forwards` (per expiry; pooled median rate for T < 0.1; drops free
    fits with rate outside [-2%, 15%]).
  - `volkit.surface.raw`: `time_to_expiry` (ACT/365 to settlement time),
    `clean_quotes` (bid > 0, ask >= bid, spread <= 50% of mid, OTM only) and
    `raw_surface` (roots filter, min 7 days, Black-76 IV via the BSM solver
    with S = F, r = q = -ln(D)/T, min 10 quotes per expiry, k = ln(K/F),
    w = iv^2 T).
  - `volkit.surface.yahoo`: OCC symbol parsing (SPX AM-settled 09:30 ET,
    SPXW and others 16:00 ET), yfinance frame conversion, `fetch_yahoo_chain`,
    `save_snapshot` / `load_snapshot` (CSV). `scripts/fetch_snapshot.py`
    writes `data/raw/<ticker>_<asof>.csv` (gitignored).
  - Tests (offline): synthetic chains of exact BSM prices recover F, D to
    about 1e-12 and a known smile to 1e-8 (1e-5 for tiny-vega wings); parity
    holds with a different vol per strike; a stale deep-wing pair is ignored;
    pooled and free fits; rate bounds; cleaning rules; root and min-quotes
    filters; symbol parsing and CSV round trip.
  - First real snapshot: `^SPX` from Yahoo, fetched 2026-11-25 ~04:55 ET
    (market closed), asof 2026-11-24 16:54 ET, spot 7201.09, 22,858 quotes,
    57 expiries, 3.2 MB. Raw surface: 9,870 quotes over 48 expiries
    (8 days to 3.1 years). Free-fit rate median 4.85% (std 1.74%). ATM vol
    about 25-26% at one week, falling to about 20% at one year. 4 expiries
    dropped by the rate bounds (fitted D > 1 or rates of 56-65%).
  - `docs/theory.md`: market data and raw surface section.
  - Merged in PR #5.
- Session 4:
  - `volkit.surface.svi` (one module): `SVIParams`, `svi_total_variance`,
    `svi_derivatives`, `butterfly_g` (Gatheral-Jacquier g(k)), `fit_svi`
    (one slice, returns `SVIFit(params, rmse, n_points, success)`),
    `fit_svi_surface` (one row per expiry, with quoted k range and RMSE in w
    and in IV), `params_from_row`, `check_arbitrage` (butterfly and calendar
    on a wide grid and on the quoted range).
  - Fit: quasi-explicit. The inner QP in (a, d, c) is solved exactly by
    active-set enumeration (9 KKT systems, batched over candidates); SLSQP
    with analytic Jacobians is used only when min variance binds. Outer step:
    15 x 15 (m, sigma) grid, then bounded Nelder-Mead.
  - Tests: SVI wing slopes; w', w'' against finite differences; g = 1 for a
    flat smile; g against a finite-difference d^2C/dK^2 of Black prices
    (Breeden-Litzenberger) to 1e-5; Vogt's slice has g < 0; exact recovery
    of 4 parameter sets to 1e-6 (rmse < 1e-9); bounds hold on noisy steep
    data; RMSE close to the noise level; inner QP at least as good as
    10-start SLSQP on 20 random problems and on a hinge case where min
    variance binds (min w = 0 to 1e-12); batch equals row-by-row; surface
    fit and check on synthetic slices; calendar and butterfly violations
    flagged on hand-built slices; quoted-range checks.
  - Real snapshot (`spx_20261124_1654.csv`, 48 expiries, 9,870 quotes): all
    48 converged, fit time 24 s. IV RMSE median 0.53 vol points, max 2.86
    (the 2027-06-30 expiry). Inside the quoted ranges: 0 butterfly
    violations, 13 calendar violations (largest gap -0.0019 in w; 4 are AM/PM
    pairs on the same date). On the wide grid [-1.5, 1.5]: 46 butterfly and
    32 calendar violations, all from extrapolated wings. Max b(1+|rho|) =
    0.44, far below Lee's 2.
  - Before m was bounded, 45 of 48 fits put m beyond the highest quoted k,
    with rho of +0.2 to +0.6 (median IV RMSE 0.49). With m in
    [k_min, k_max], 45 of 48 sit at m = k_max, median rho -0.03.
  - `docs/theory.md`: SVI and static-arbitrage sections.
  - Merged in PR #6.
- Session 4b (SSVI, 2026-11-30):
  - `volkit.surface.ssvi`: `SSVIParams(rho, eta, gamma)`, `ssvi_phi`
    (power law), `ssvi_total_variance`, `ssvi_to_svi` (SSVI slice as raw
    SVI parameters), `atm_theta` (theta_t = raw SVI w(0), weighted isotonic
    regression on T), `fit_ssvi` (one global fit, returns `SSVIFit`) and
    `fit_ssvi_surface` (rows in `fit_svi_surface` format plus `theta_raw`
    and `theta`, so `check_arbitrage` works unchanged).
  - Tests (40): w(0, theta) = theta; phi against its closed form for
    gamma = 1/2; SSVI equals the raw SVI from `ssvi_to_svi` to 1e-13;
    random parameters on the boundary eta(1 + |rho|) = 2 with increasing
    theta pass `check_arbitrage` on both grids, and the Gatheral-Jacquier
    inequalities hold on a theta grid from 1e-6 to 1e3; eta = 4,
    rho = -0.9 gives g < -0.1; a decreasing theta is flagged as calendar
    arbitrage; isotonic step keeps increasing theta and pools a violating
    pair to its weighted mean; analytic gradient matches central
    differences to 1e-6; exact recovery of 4 parameter sets to 1e-6
    (rmse < 1e-9), including one with the constraint active; constraints
    hold on data generated outside the feasible set; multi-start is never
    worse than a single start; RMSE close to the noise level; end-to-end
    fit on a synthetic SSVI surface through `fit_svi_surface`.
  - Real snapshot (`spx_20261124_1654.csv`, 48 expiries, 9,870 quotes):
    rho = -0.643, eta = 1.217, gamma = 0.5. Both the constraint
    eta(1 + |rho|) <= 2 and the bound gamma <= 0.5 are active. SSVI fit
    0.42 s (raw SVI 9.3 s in the same run). Isotonic step changed 4 theta
    values: the 2027-03-19 AM/PM pair (0.01418 and 0.01393 to 0.01415) and
    2027-06-17 / 2027-06-30 (0.02757 and 0.02675 to 0.02731).
  - Raw SVI against SSVI on that snapshot: IV RMSE median 0.53 against 1.98
    vol points, max 2.86 against 3.33; pooled RMSE in w 2.2e-3 against
    6.6e-3. Arbitrage violations (wide grid / quoted range): butterfly
    46 / 0 against 0 / 0, calendar 32 / 13 against 0 / 0. SSVI misses most
    at the short end (3.0-3.3 vol points at 8-10 days) and on AM-settled
    expiries up to 6 months out (2.1-3.0); beyond 9 months it is 0.75-1.67.
  - `docs/theory.md`: SSVI section (parametrisation, link to raw SVI,
    proof that the power-law conditions imply the Gatheral-Jacquier
    conditions, fit, gradient).
  - Merged in PR #7.

- Session 5 (viz and app, 2026-11-30):
  - Dependencies: plotly 7.2.0 (core), streamlit 1.67.0 (extra `app`).
    plotly has no type information: mypy skips its imports. CI installs the
    `app` extra.
  - `volkit.surface.pipeline`: `fit_snapshot(snap, roots)` returns
    `SurfaceResult` (raw quotes with `iv_bid` / `iv_ask`, raw SVI and SSVI
    fits with arbitrage-check columns, SSVI parameters); `quote_ivs` gives
    the Black-76 IV of any price column.
  - `volkit.surface.demo`: `synthetic_snapshot(seed, noise)`, an SPX-like
    chain from known F, D (r = 4%, q = 1.3%), ATM vol
    0.16 + 0.05 e^{-4T} and SSVI (rho -0.7, eta 1.1, gamma 0.4); BS mids
    with 0.2% noise, spread 2% of mid (at least 0.10) on a 0.05 tick;
    13 expiries, 1,560 quotes.
  - `volkit.viz`: `smile_figure`, `surface_3d_figure` (each expiry drawn
    only on its quoted k range), `term_structure_figure`,
    `fit_quality_figure`, `arbitrage_figure`, `mc_convergence_figure`,
    `tree_convergence_figure`, `american_european_figure`, `model_iv`.
  - `app/streamlit_app.py`: sidebar source (local snapshot, synthetic demo,
    live Yahoo fetch when yfinance is installed; `$VOLKIT_DATA_DIR`
    overrides `data/raw/`); tabs Surface, Smiles, Fit & arbitrage, Pricers;
    fits cached with `st.cache_data`.
  - Tests (20): the demo chain has a call and put on every strike, ticks of
    0.05 and a reproducible seed; noiseless demo mids invert to the model
    smile within the tick bound 0.025 / vega; the pipeline recovers the
    demo's F (rtol 5e-4), D (atol 3e-3), theta (rtol 1%), rho, eta, gamma
    (within 0.02, 0.05, 0.02) and SSVI is arbitrage-free; bid <= mid <= ask
    IVs; `quote_ivs` on mid reproduces `raw_surface`'s iv to 1e-10; every
    figure plots the library's own numbers (model curves, MC price and
    2 stderr, tree errors, BS and American values); Streamlit `AppTest`
    runs the app on the demo without exceptions (8 charts).
  - Demo pipeline run: F within 1.4e-4, rho -0.6998, eta 1.107,
    gamma 0.398; fit about 3 s.
  - Checked in the browser on the real snapshot: all tabs render; numbers
    match session 4b (9,870 quotes, 48 expiries, median IV RMSE 0.53 SVI and
    1.98 SSVI); BS reference 10.4506 for S = K = 100, T = 1, r = 5%,
    sigma = 20%. Fixed while checking: the 3D surface showed extrapolated
    wings (now masked to each quoted range), black reference lines were
    invisible on the dark theme (now grey), and long metric values were cut
    off.
  - Second snapshot: fetched 2026-11-30 at 09:40 and 09:42 ET, but Yahoo
    still served the 2026-11-27 (day after Thanksgiving, half-day) chain:
    `spx_20261127_1338.csv`, spot 7297.49 stamped 13:38 ET, latest option
    trade 13:18 ET. 22,590 quotes, 58 expiries; 8,562 quotes and 47 expiries
    after cleaning. IV RMSE median 0.36 (raw SVI) against 2.33 (SSVI), max
    0.85 against 4.10. SSVI rho -0.5957, eta 1.2534, gamma 0.5; both bounds
    bind again. Raw SVI has 14 in-range calendar violations; SSVI none.
  - Spot against parity forwards: a linear fit of ln F on T over expiries
    with T < 0.1 gives r - q = 3.28% and F(T -> 0) = 7100.65 on 11-24
    (spot gap -100.44 points, -1.395%), and r - q = 3.47% and
    F(T -> 0) = 7320.38 on 11-27 (gap +22.89 points, +0.314%).
  - Live snapshot: `spx_20261130_1113.csv`, fetched 11:27 ET on 2026-11-30,
    as of 11:13 ET (latest option trade 11:13:05), spot 7338.72. 22,590
    quotes, 58 expiries; 9,375 quotes and 49 expiries after cleaning.
    Same fit: r - q = 4.02%, F(T -> 0) = 7333.04, gap -5.68 points
    (-0.077%), so the earlier gaps came from stale data outside the
    regular session. IV RMSE median 0.44 (raw SVI) against 2.57 (SSVI), max
    1.29 against 4.87. SSVI rho -0.6139, eta 1.2392, gamma 0.5; both bounds
    bind. Raw SVI has 17 in-range calendar violations; SSVI none.
  - Merged in PR #8.
- Session 6 (README and v1.0, 2026-12-05):
  - README rewritten: features, results table on the 2026-11-30 SPX
    snapshot (recomputed this session: 9,375 quotes, 49 expiries; IV RMSE
    median 0.44 raw SVI against 2.57 SSVI, max 1.29 against 4.87; calendar
    violations on the quoted range 17 against 0; wide-grid butterfly /
    calendar 45 / 30 against 0 / 0), validation summary, quickstart (run and
    checked), app, data policy, layout, references.
  - Figures in `docs/img/`: the library's plotly figures on that snapshot,
    written to HTML and screenshotted with headless Edge at 1116 x 636 (the
    browser pane only gives 800-pixel JPEGs). The 3D surface uses camera eye
    (1.6, -1.6, 0.8) for the image only; the library default is unchanged.
    Not regenerated automatically.
  - `app/requirements.txt` (`-e .[app]`) for Streamlit Community Cloud.
    Checked locally: a fresh Python 3.12 venv installed from it at the repo
    root imports volkit from `src/` and streamlit.
  - Version 1.0.0 in `pyproject.toml` (and `uv.lock`); `CHANGELOG.md`.
  - `.claude/launch.json` committed.
  - Merged in PR #9. Deployed by the user on Streamlit Community Cloud:
    https://volkit-r7mi5yxahsqwsxtthgnltn.streamlit.app/. The
    `app/requirements.txt` install (`-e .[app]`) works there. Checked in the
    browser: the synthetic demo loads (660 quotes, 13 expiries, SSVI
    rho -0.700, eta 1.107, gamma 0.398) and the Pricers tab renders
    (Black-Scholes 10.4506). README link updated.
  - Link commit pushed straight to `main` (no PR, chosen by the user);
    tag `v1.0.0` on it; GitHub release "volkit 1.0.0" created by the user
    from `CHANGELOG.md`.

## Decisions
- Python 3.12 only (`requires-python = ">=3.12"`, CI on 3.12).
- mypy `strict = true` on `src/`.
- scipy has no type information: mypy skips type-checking scipy imports
  (override in `pyproject.toml`) instead of adding `scipy-stubs`.
- Runtime dependencies: numpy, scipy, pandas. plotly and streamlit deferred to
  session 5.
- Dev dependencies: pytest, ruff, mypy, pandas-stubs.
- MIT license.
- The user makes all commits; Claude suggests messages and files to stage.
- Commits use the GitHub no-reply email; no personal email in the repo.
- Pricing includes a continuous dividend yield `q` (default 0).
- Calls and puts are selected with `call: bool | bool array`, so one call can
  price or invert a mix of OTM calls and puts.
- Greeks are raw derivatives: vega per 1.00 vol, theta per year, rho per 1.00
  rate.
- Inputs S, K, T, sigma must be strictly positive (ValueError otherwise); no
  special-casing of T = 0.
- IV solver stops on a tolerance in sigma (`xtol = 1e-12`), not in price. The
  plan said a 1e-10 price tolerance; that left sigma errors up to 7e-5 for
  low-vega options, because sigma error is about price error / vega.
- European options stay the main focus of volkit. American exercise is a
  secondary feature, added only to the binomial tree (see Next steps).
- Market data for the surface (session 3) should be European-style index
  options (e.g. SPX), so Black-Scholes implied vols are exact. American
  single-stock options would bias implied vol upward through the
  early-exercise premium, mostly for ITM puts.
- Monte Carlo and the tree take scalar inputs only: they are reference
  pricers for validation; vectorised `bs_price` is the surface tool.
- MC samples S_T exactly in one step (no Euler scheme); path simulation only
  if path-dependent payoffs are added later.
- With antithetic variates the stderr is computed from pair averages, and
  n_paths must be even.
- No American Monte Carlo (Longstaff-Schwartz); American exercise is tree-only.
- American put reference: Hull, *Risk Management and Financial
  Institutions*, 4th ed., Appendix F (pp. 605-606), checked by the user from
  the book. volkit: 4.4885 (n = 5), 4.2634 (30), 4.2720 (50), 4.2781 (100).
  Test tolerance is half the last printed digit.
- From session 3, Claude asks the user about every important engineering
  decision (rule in CLAUDE.md).
- Data source: Yahoo Finance via yfinance, an optional extra
  (`uv sync --extra data`), imported only inside `fetch_yahoo_chain`. The
  CBOE delayed-quotes endpoint returns 403 to scripts. Snapshots are saved to
  CSV in `data/raw/` (gitignored, not redistributed). Library and tests run
  offline from saved snapshots.
- Forward and discount factor come from put-call parity, not external r
  and q.
- Forward fit uses the 20 strikes nearest spot (not smallest |C - P|, which
  picked a stale deep-wing quote on real data).
- Expiries with T < 0.1 use the median free-fit rate of longer expiries;
  free fits with rate outside [-2%, 15%] are dropped.
- Cleaning defaults: bid > 0, ask >= bid, spread <= 50% of mid, OTM only,
  >= 7 days, >= 10 quotes per expiry; SPX surface uses roots SPX and SPXW only
  (SPXO dropped, settlement unknown).
- Expiry includes settlement time (SPX 09:30 ET, SPXW 16:00 ET); time is
  ACT/365 from the underlying's last price time.
- Session 4 (SVI), all chosen by the user:
  - Raw SVI per expiry (not SSVI), all in one module `surface/svi.py`.
  - Quasi-explicit fit (Zeliade); objective: total variance, equal weights.
  - Constraints in the fit: b >= 0, |rho| <= 1, sigma in [1e-3, 1],
    Lee b(1+|rho|) <= 2, exact min variance a + b sigma sqrt(1-rho^2) >= 0
    (convex). Butterfly and calendar arbitrage are reported, not enforced.
  - Outer search: 15 x 15 grid, then bounded Nelder-Mead; xatol 1e-8,
    fatol 1e-14 n mean(w)^2 (w scaled by its mean).
  - m bounded to the quoted k range [k_min, k_max] (originally twice the
    range); changed after the real-data fit showed the vertex escaping the
    data.
  - Arbitrage checks on a fixed grid of 1,001 points on [-1.5, 1.5] and on
    each slice's quoted range; tolerance 1e-10.
  - Grid stage vectorised (batched KKT solves). The analytic SLSQP
    Jacobians took the real fit from 112 s to 24 s; batching alone gave
    80 s.
- SVI vertex and calendar violations (chosen by the user, 2026-11-30): add
  an SSVI surface fit (Gatheral-Jacquier 2014) next to raw SVI. Raw SVI stays
  as the close per-slice fit; SSVI is the arbitrage-free surface. Accepting
  raw SVI as it is, enforcing calendar in a sequential raw SVI fit, and
  looser cleaning for far-OTM calls were rejected.
- SSVI design (chosen by the user, 2026-11-30):
  - Power-law phi(theta) = eta / (theta^gamma (1+theta)^(1-gamma)); free of
    static arbitrage when eta(1+|rho|) <= 2 and gamma <= 1/2 (rejected:
    Heston-like phi, too flat a short-dated skew for SPX; both).
  - theta_t = raw SVI fit at k = 0, made non-decreasing with weighted
    isotonic regression (rejected: market interpolation at k = 0, free
    theta_t in a joint fit).
  - Global fit of (rho, eta, gamma): total-variance SSE over all quotes,
    equal weights; multi-start SLSQP; bounds rho in [-0.999, 0.999],
    eta > 0, gamma in [0.01, 0.5]; constraints eta(1 +/- rho) <= 2
    (rejected: differential evolution, reparametrised Nelder-Mead).
  - New module `surface/ssvi.py`; `fit_ssvi_surface` returns per-expiry rows
    in raw SVI form (same columns as `fit_svi_surface`, plus theta), so
    `check_arbitrage` and plots are reused (rejected: own SSVIFit type).
  - Defaults set while implementing (accepted by the user, 2026-11-30): isotonic
    weights = quotes per expiry; 15 starts (rho in {-0.9, -0.45, 0, 0.45,
    0.9} x gamma in {0.1, 0.3, 0.5}), eta_0 = 1 / (1 + |rho_0|); SLSQP
    ftol 1e-12 (SSE in units of mean(w)^2), maxiter 500. Each SLSQP result
    is clipped to the feasible set before the starts are compared: on data
    outside the feasible set, SLSQP ended (status 8) with eta(1 + |rho|) up
    to 2.001, and the lowest objective was the most infeasible run.
- After SSVI (chosen by the user, 2026-11-30): go to session 5 and take a
  market-hours snapshot; SSVI improvements stay an open issue.
- Session 5 design (chosen by the user, 2026-11-30):
  - plotly is a core runtime dependency (`volkit.viz` is part of the
    library); streamlit goes in an optional extra `app` (rejected: both as
    extras, both core).
  - Figures: smile per expiry (market IV with bid/ask IV, raw SVI and SSVI
    overlaid), 3D SSVI surface and ATM term structure (theta raw and
    isotonic), fit and arbitrage diagnostics (IV RMSE per expiry, min g,
    calendar gaps), pricer comparison (BS vs MC with stderr bands vs tree;
    tree error against n; American vs European put).
  - App data: local snapshots from `data/raw/`, a built-in synthetic
    SPX-like demo (used when no snapshot exists, e.g. when deployed), and an
    optional live Yahoo fetch when the `data` extra is installed. Nothing
    from Yahoo is committed (rejected: live fetch only, committing a
    processed snapshot).
  - Layout: one page, sidebar + tabs, `app/streamlit_app.py` (rejected:
    multipage).
- Session 6 (chosen by the user, 2026-12-05):
  - Deploy on Streamlit Community Cloud (rejected: Hugging Face Spaces, no
    deploy).
  - Cloud dependencies: `app/requirements.txt` with `-e .[app]`. Cloud reads
    the entrypoint folder before the repo root, and a uv.lock before a
    requirements.txt in the same folder; its docs don't say whether uv.lock
    installs extras, and streamlit is an extra. Fallback if Cloud can't
    install from the repo root: pin `volkit[app] @ git+...@v1.0.0`
    (rejected for now: library frozen at the tag; relying on the root
    uv.lock: streamlit may be missing).
  - README figures are screenshots, no kaleido dependency (rejected: kaleido
    export script, no images).
  - README figures and numbers from the live 2026-11-30 SPX snapshot
    (rejected: synthetic demo, both).
  - v1.0: version 1.0.0 and CHANGELOG; commit `.claude/launch.json`. CI
    action bumps and type-checking `app/` stay open issues.

## Open issues
- `app/` is not type-checked (mypy runs on `src/` only).
- The app refits a snapshot on first load (about 10 s for SPX); results are
  cached per file for the session.
- CI uses `actions/checkout@v4` and `astral-sh/setup-uv@v6`; check for newer
  major versions.
- Python installs done from inside the Claude desktop app land in the app's
  private folder. Install Python versions from your own terminal.
- IV solver: low-vega options fall back to bisection and can take up to about
  100 iterations. Fine for thousands of quotes; a better initial guess or
  Jäckel's "Let's Be Rational" would cut this if speed matters later.
- IV accuracy is limited to about 1e-16 * price / vega by floating point; the
  tests check sigma to 1e-7 only where vega > 1e-6.

- CRR error oscillates in n; Richardson extrapolation or averaging n and n+1
  would speed convergence if needed.
- Yahoo's spot and option quotes are only synchronous during the regular
  session. F(T -> 0) - spot was -1.395% on 11-24 (fetched with the market
  closed) and +0.314% on 11-27 (half day, spot stamped 20 minutes after the
  last option trade), but -0.077% on the live 11-30 snapshot. At 09:40 ET
  on 11-30 Yahoo was still serving Friday's chain; by 11:27 ET it was live
  (about 15 minutes delayed). Fetch mid-session, and keep using the parity
  forward rather than Yahoo's spot.
- Free-fit rates still scatter (std 1.7%, max 11.9%); a robust fit or a
  smooth rate curve could tighten them.
- The 2027-06-30 SPXW expiry has a lower minimum IV (11.8%) and a higher ATM
  IV (21.7%) than its neighbours (about 14% and 20.7%); check its forward.
- Yahoo quotes have no timestamp of their own; `last_trade` ranges back to
  2023 for some contracts. No volume or open-interest filter yet.

- SVI vertex: on SPX the fitted raw SVI m sits at the highest quoted k for
  45 of 48 expiries, and raw SVI has 13 in-range calendar violations. SSVI
  now gives an arbitrage-free surface, but raw SVI itself is unchanged.
- SSVI is too stiff for SPX: both eta(1 + |rho|) <= 2 and gamma <= 0.5 bind,
  and the IV RMSE median is 1.98 vol points against 0.53 for raw SVI,
  worst at the short end. Options: (a) enforce the butterfly conditions
  only on the observed theta range, which allows gamma > 0.5;
  (b) eSSVI (rho depending on theta, Hendriks and Martini 2019); (c) use
  SSVI as the starting point and calendar floor for raw SVI slices
  (Gatheral and Jacquier, Section 5); (d) accept it.
- AM-settled expiries fit worse under SSVI than the PM expiry on the same
  date (e.g. 2027-01-15: 2.81 against 1.48 vol points); their theta may sit
  out of line with their neighbours.
- The min-variance constraint often binds on real data: one 37-day slice
  needed 60 SLSQP fallbacks (out of 225 grid candidates plus 82 Nelder-Mead
  steps). That is the slow path and most of the 24 s.
- Equal weights in w let long expiries and wide-spread wings dominate;
  spread or vega weights are an option.

- The deployed app's sidebar shows "Live fetch needs the data extra: `uv sync
  --extra data`", which means nothing to a visitor; hide it when deployed.
- README figures are static screenshots; regenerate them by hand if the
  figures or the snapshot change.

## Next steps
1. After v1.0: SSVI improvements (eSSVI or SSVI as a calendar floor for raw
   SVI), CI action versions, mypy on `app/`.
