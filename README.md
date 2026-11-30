# Noise or News at the Opening Bell?

Replication code and data for

> Pinsky, E. (2026). *Noise or News at the Opening Bell? Fund-Specific Pricing Errors and the Overstatement of Overnight Risk in Growth–Value ETF Spreads.* Submitted to *Risks* (revised version).

The value-minus-growth spread of US style ETFs often reverses sharply between the overnight and the following intraday session. The paper shows that this reversal is fund-specific error in opening prices, not style-level return dynamics. It uses two designs:

1. **Sister indices, 2001–2026.** Each iShares Russell style spread is compared with the iShares S&P style spread covering the same size segment.
2. **Same index, 2011–2026.** iShares, Vanguard and SPDR funds that track the *identical* style index are compared with each other. This design also measures each fund's own opening and closing noise and relates it to liquidity, and it evaluates the consequences for overnight risk measures (variance forecasts, VaR).

## Reproduce the results

```bash
pip install -r requirements.txt
python code/download_alpaca.py   # optional: Alpaca SIP opens for the validation (free API keys)
python code/run_all.py           # every table, figure and results file of the revised paper
```

`run_all.py` runs the four analysis scripts in the required order and takes about a minute. Without the Alpaca file it skips the validation (Tables 2 and 3) and runs everything else. The repository already contains all outputs, so you can check numbers without running anything.

Run the scripts individually in this order: `analysis.py`, `same_index.py`, `alpaca_validation.py`, `revision.py`. Both `alpaca_validation.py` and `revision.py` import and re-run `same_index.py`, which writes the original version of `tab_var.tex`; `revision.py` must run last so that the revised Table 24 is kept.

## Contents

| Path | Description |
|---|---|
| `code/analysis.py` | Long-sample tests (2001–2026): sister correlations, own vs. cross reversal, IV, noise variance, subperiods, print quality, liquidity panel, closing boundary, session risk, paper profits, robustness |
| `code/same_index.py` | Same-index tests (2011–2026): own vs. same-index cross reversal, three-fund decomposition of fund-level noise, liquidity within index and year, risk correction, variance forecasts, VaR, paper profits, robustness |
| `code/revision.py` | Analyses added in the revision: vendor-data checks, weak-instrument diagnostics, correlated pricing errors, dividend days, SPDR/Vanguard index alignment, forecast sensitivity, revised VaR and backtests, over-identification, stress periods, structural breaks |
| `code/alpaca_validation.py` | Independent validation of the Yahoo opening prices with consolidated-tape (SIP) opens from Alpaca |
| `code/run_all.py` | Runs all of the above in the required order |
| `code/download_data.py` | Re-downloads all 41 price series from Yahoo Finance |
| `code/download_alpaca.py` | Downloads the Alpaca SIP opening prices into `data_alpaca/` (not included in the repository) |
| `code/check_data.py` | Compares a data folder with the files used in the paper |
| `data/` | Daily prices for the 41 funds (see *Data* below) |
| `data/MANIFEST.csv`, `data/CHECKSUMS.sha256` | SHA-256 hash, row count and date range of each data file |
| `results/` | Full-precision CSVs behind every number in the text |
| `tables/` | LaTeX tables, as input by the manuscript |
| `figures/` | Figures (PDF for the manuscript, PNG for viewing) |

## Map from the paper to the outputs

Table and figure numbers refer to the revised manuscript.

| Paper | LaTeX output | Underlying estimates | Script |
|---|---|---|---|
| Table 1 – Internal consistency checks of the vendor data | `tab_validation.tex` | `validation.csv` | revision |
| Table 2 – Yahoo vs. Alpaca SIP opening prices | `tab_alpaca_agree.tex` | `alpaca_agreement.csv`, `alpaca_splits.csv` | alpaca_validation |
| Table 3 – Main same-index results with Yahoo and SIP opens | `tab_alpaca_tests.tex` | `alpaca_tests.csv`, `alpaca_fund_noise.csv` | alpaca_validation |
| Table 4 – ETFs and print quality | `tab_data.tex` | `data_summary.csv` | analysis |
| Table 5 – Russell/S&P sister correlations | `tab_sister.tex` | `sister_corr.csv` | analysis |
| Table 6 – Own vs. sister reversal, IV, noise | `tab_owncross.tex` | `own_cross.csv` | analysis |
| Table 7 – Subperiods (long sample) | `tab_sub.tex` | `subperiods.csv` | analysis |
| Table 8 – Print quality (long sample) | `tab_quality.tex` | `quality.csv` | analysis |
| Table 9 – Noise and liquidity over time | `tab_liq.tex` | `liquidity_panel.csv`, `annual_panel.csv` | analysis |
| Table 10 – Closing boundary | `tab_close.tex` | `closing.csv` | analysis |
| Table 11 – Same-index sister correlations | `tab_samecorr.tex` | `same_corr.csv` | same_index |
| Table 12 – Own vs. same-index reversal (main test) | `tab_same.tex` | `same_test.csv` | same_index |
| Table 13 – Instrument relevance and weak-IV-robust inference | `tab_ivdiag.tex` | `iv_diag.csv` | revision |
| Table 14 – Same-index subperiods | `tab_samesub.tex` | `same_sub.csv` | same_index |
| Table 15 – Print quality (same index) | `tab_samequal.tex` | `same_quality.csv` | same_index |
| Table 16 – Correlated opening errors across funds | `tab_corrsens.tex` | `corr_sensitivity.csv`, `common_shock.csv` | revision |
| Table 17 – Fund-level opening and closing noise | `tab_fundnoise.tex` | `fund_noise.csv` | same_index |
| Table 18 – Fund noise vs. liquidity within index-year | `tab_fundliq.tex` | `fund_liq.csv`, `fund_panel.csv` | same_index |
| Table 19 – Noise-corrected session risk (long sample) | `tab_risk.tex` | `risk.csv`, `single_etf.csv` | analysis |
| Table 20 – Noise-corrected session risk (same index) | `tab_samerisk.tex` | `same_risk.csv` | same_index |
| Table 21 – Two estimates of the efficient overnight variance | `tab_overid.tex` | `overid.csv` | revision |
| Table 22 – Overnight variance forecasts | `tab_forecast.tex` | `forecast.csv` | same_index |
| Table 23 – Sensitivity of the forecast comparison | `tab_fcsens.tex` | `forecast_sensitivity.csv` | revision |
| Table 24 – Overnight VaR | `tab_var.tex` | `var_revised.csv` | revision |
| Table 25 – VaR backtests against own and sister targets | `tab_backtest.tex` | `backtest.csv` | revision |
| Table 26 – Paper profits (long sample) | `tab_profits.tex` | `paper_profits.csv` | analysis |
| Table 27 – Paper profits (same index) | `tab_sameprof.tex` | `same_profits.csv` | same_index |
| Table 28 – Robustness (long sample) | `tab_robust.tex` | `robust.csv` | analysis |
| Table 29 – Robustness (same index) | `tab_samerobust.tex` | `same_robust.csv` | same_index |
| Table 30 – Results excluding dividend days | `tab_exdiv.tex` | `exdiv.csv` | revision |
| Table 31 – Calm and stressed markets | `tab_stress.tex` | `stress.csv` | revision |
| Table 32 – Structural-break tests | `tab_breaks.tex` | `breaks.csv` | revision |
| Table A1 – Funds in the same-index sample | `tab_funds.tex` | `fund_list.csv`, `family_summary.csv` | same_index |
| Table A2 – All same-index pairs | `tab_pairs.tex` | `same_pairs.csv` | same_index |
| Table A3 – Tracking of SPDR and Vanguard funds vs. iShares | `tab_spdr.tex` | `spdr_tracking.csv` | revision |
| Figure 1 – Russell/S&P correlations by year | `fig_sister.pdf` | — | analysis |
| Figure 2 – Rolling own/cross correlations (long sample) | `fig_rolling.pdf` | — | analysis |
| Figure 3 – Noise share vs. dollar volume | `fig_liq.pdf` | `annual_panel.csv` | analysis |
| Figure 4 – Rolling own/cross correlations (same index) | `fig_samerolling.pdf` | — | same_index |
| Figure 5 – Fund-level opening noise by year | `fig_fundnoise.pdf` | `fund_panel.csv` | same_index |
| Figure 6 – Overnight volatility forecasts | `fig_forecast.pdf` | `forecast.csv` | same_index |
| Figure A1 – Trailing returns of SPDR and Vanguard funds | `fig_spdr.pdf` | `spdr_tracking.csv` | revision |
| 24 August 2015 example | — | `aug2015.csv` | analysis |

`same_index.py` also writes `results/var.csv`, the VaR table of the submitted version; the revised Table 24 uses `var_revised.csv`. Kupiec and Christoffersen p-values are in `backtest.csv`.

## Data

**Funds.** The data cover 41 funds: 18 iShares, 15 Vanguard and 8 SPDR. Each `data/<TICKER>.csv` has the columns `Date, Open, High, Low, Close, Adj Close, Volume, Dividends`. Open, High, Low and Close are split-adjusted but not dividend-adjusted. `Adj Close` is adjusted for both splits and dividends. All files come from a single Yahoo Finance download, so dividend adjustments are consistent across funds.

| Index | iShares | Vanguard | SPDR |
|---|---|---|---|
| Russell 1000 / Growth / Value | IWB / IWF / IWD | VONE / VONG / VONV | — |
| Russell Midcap / Growth / Value | IWR / IWP / IWS | — | — |
| Russell 2000 / Growth / Value | IWM / IWO / IWN | VTWO / VTWG / VTWV | — |
| S&P 500 / Growth / Value | IVV / IVW / IVE | VOO / VOOG / VOOV | SPY / SPYG / SPYV |
| S&P MidCap 400 / Growth / Value | IJH / IJK / IJJ | IVOO / IVOG / IVOV | MDY / MDYG / MDYV |
| S&P SmallCap 600 / Growth / Value | IJR / IJT / IJS | VIOO / VIOG / VIOV | — / SLYG / SLYV |

**Samples.**
- *Long sample:* 4 September 2001 – 25 September 2026, iShares funds only, 6302 trading days.
- *Same-index sample:* 3 January 2011 – 25 September 2026, excluding 24 August 2015, 3955 trading days. It starts in 2011 because the SPDR style funds tracked other indices before then: their annual returns differ from the iShares funds' by up to 24 percentage points before 2011 and by at most 1.3 points afterwards. The Vanguard funds launched in September 2010.

**Session returns.**
- close-to-close: `cc = AdjClose_t / AdjClose_{t-1} - 1`
- intraday: `id = Close_t / Open_t - 1`
- overnight: `on = (1 + cc) / (1 + id) - 1`

The overnight return is defined residually, so it includes dividends.

**Source and terms.** All prices come from Yahoo Finance and remain subject to Yahoo's terms of use. They are included only so the paper can be reproduced exactly. The MIT license covers the code, not the data.

### Re-downloading the data

```bash
python code/download_data.py --out data_new
python code/check_data.py --dir data_new
```

`download_data.py` calls yfinance with `auto_adjust=False`. **Do not change this setting.** Since yfinance 0.2.51 the default replaces raw opens and closes with dividend-adjusted values and drops `Adj Close`, which silently breaks the overnight/intraday split.

Yahoo revises historical dividend adjustments, so a fresh download will rarely be byte-identical to the files used in the paper. `check_data.py` reports, file by file, the largest change in the session returns, in basis points. For example, a re-download of the iShares files moved session returns by at most 0.02 bps. To run the analysis on a fresh download, replace `data/` with `data_new/`.

## Independent validation with SIP opening prices

Tables 2 and 3 compare the Yahoo opening prices with daily opening prices from the consolidated tape (SIP feed), obtained through the Alpaca Market Data API, for all 41 funds from 4 January 2016 to 29 December 2023. The Alpaca prices are not included in this repository. To reproduce the validation:

1. Open a free account at Alpaca and create API keys.
2. Download the raw (not split-adjusted) SIP opening prices:

   ```bash
   export APCA_API_KEY_ID=...
   export APCA_API_SECRET_KEY=...
   python code/download_alpaca.py   # writes data_alpaca/alpaca_daily_open.csv
   ```

   The file should contain 82,492 fund-days: 41 funds and 2,012 trading days from 2016-01-04 to 2023-12-29. The raw prices contain 26 share splits, 23 within the period and 3 after it (IJH, IWF, VOOG), which `alpaca_validation.py` removes by comparison with the split-adjusted Yahoo opens.
3. Run `python code/run_all.py`.

Use raw prices, not Alpaca's split-adjusted series: Alpaca rounds split-adjusted prices to the cent, which adds small differences on days before a split and changes the mean and 99th percentile in Table 2. The validation keeps the Yahoo closing prices, so the comparison isolates the opening price. It also writes `results/alpaca_open_diff.csv`, the fund-day differences between the two opens, which is not included in the repository because it contains the Alpaca prices.

## Methods in brief

- **Noise variance of a spread.** Estimated by `Cov(n_A, d_B − d_A)`, where `n` is the overnight spread, `d` the intraday spread and `B` a sister fund (or the average of same-index sisters).
- **Reversal net of noise.** The instrumental-variable slope regresses `d_A` on `n_A`, using the sister overnight spread as the instrument.
- **Fund-level noise (three-cornered hat).** For funds A, B, C on the same index:
  - `S_AB = −Cov(n_A − n_B, d_A − d_B) = σ²_A + σ²_B`
  - `σ²_A = (S_AB + S_AC − S_BC)/2`
  - The closing-price analogue uses the intraday difference at t and the overnight difference at t+1.
- **Variance forecasts.** Evaluated against the proxy `n_A · n̄_B` with squared-error loss and Diebold–Mariano tests.
- **Standard errors.** Newey–West with 10 lags unless the table states otherwise.

See Section 3 of the paper for the measurement model.

## License and citation

Code is under the MIT License (see `LICENSE`). Please cite the paper if you use the code; `CITATION.cff` has the details.
