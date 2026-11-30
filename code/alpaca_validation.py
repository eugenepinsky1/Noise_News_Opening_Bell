"""Independent validation of the Yahoo Finance opening prices with SIP data from Alpaca.

Input: data_alpaca/alpaca_daily_open.csv (ticker, date, open), daily opening prices
from the Alpaca Market Data API, SIP (consolidated) feed, raw (unadjusted) prices,
4 January 2016 to 29 December 2023, for all 41 funds. Create it with
code/download_alpaca.py.

The script (i) puts the Alpaca opens on the same split-adjusted basis as the Yahoo
opens, (ii) measures the agreement between the two vendors, and (iii) re-estimates the
main same-index tests, the fund-level opening noise and the VaR overstatement with the
Alpaca opens in place of the Yahoo opens, keeping the Yahoo closes. Tables:
tab_alpaca_agree, tab_alpaca_tests (reviewer 1, comment 6).

Run after same_index.py (it imports it).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats

import same_index as S

ROOT = S.ROOT
RES, TAB = S.RES, S.TAB
f, star, cov_t, nwv = S.f, S.star, S.cov_t, S.nw_var_mean
BP = S.BP
A0, A1 = "2016-01-04", "2023-12-29"
Z99 = stats.norm.ppf(0.99)
COL = "RevisionMagenta"


def table(caption, label, colspec, header, lines, wide=True, size="\\footnotesize"):
    body = S.table(f"\\XRev{{{caption}}}", label, colspec, header, lines, wide=wide, size=size)
    return body.replace("\\centering\n", f"\\centering\n\\color{{{COL}}}\n", 1)


# ------------------------------------------------------------------ 1. split adjustment
alp = pd.read_csv(ROOT / "data_alpaca" / "alpaca_daily_open.csv", parse_dates=["date"])
OPEN_Y, OPEN_A, SPLITS = {}, {}, []
for t, g in alp.groupby("ticker"):
    y = pd.read_csv(S.DATA / f"{t}.csv", index_col=0, parse_dates=True).sort_index()
    y = y[~y.index.duplicated(keep="last")]
    m = g.set_index("date").open.to_frame("raw").join(y[["Open", "Close"]], how="inner")
    # Alpaca returns raw prices; the Yahoo series are split-adjusted to the latest split.
    # The ratio is an integer split factor that changes only on split dates.
    k = (m.raw / m.Open).round()
    assert (k >= 1).all() and k.is_monotonic_decreasing, t
    for d, v in k[k.diff().fillna(0) != 0].items():
        SPLITS.append(dict(t=t, date=d, before=int(k.shift(1)[d]), after=int(v)))
    if k.iloc[-1] > 1:
        SPLITS.append(dict(t=t, date=pd.NaT, before=int(k.iloc[-1]), after=1))
    OPEN_A[t] = m.raw / k
    OPEN_Y[t] = m.Open
pd.DataFrame(SPLITS).to_csv(RES / "alpaca_splits.csv", index=False)
NSPLIT_IN = sum(1 for s in SPLITS if pd.notna(s["date"]))
NSPLIT_AFTER = sum(1 for s in SPLITS if pd.isna(s["date"]))

# ------------------------------------------------------------------ 2. agreement
FAMOF = {}
for t in ("IWP", "IWS", "IWR"):
    FAMOF[t] = "I"
for ix in S.STYLE:
    for fam, (g, v) in S.STYLE[ix].items():
        FAMOF[g] = FAMOF[v] = fam
    for fam, t in S.BENCH[ix].items():
        FAMOF[t] = fam

rec = []
for t in OPEN_A:
    yy = pd.read_csv(S.DATA / f"{t}.csv", index_col=0, parse_dates=True).sort_index()
    yy = yy[~yy.index.duplicated(keep="last")]
    ext = ((yy.Open >= yy.High) | (yy.Open <= yy.Low)).astype(float)
    d = pd.DataFrame({"y": OPEN_Y[t], "a": OPEN_A[t]})
    d = d[(d.index >= A0) & (d.index <= A1)]
    d["bp"] = (d.a / d.y - 1) * BP
    # Yahoo rounds split-adjusted prices to the cent; allow the rounding of both series
    d["tick"] = (d.a - d.y).abs() <= 0.0051 + 1e-9
    d["ext"] = ext.reindex(d.index)
    d["year"] = d.index.year
    d["t"] = t
    d["fam"] = FAMOF[t]
    rec.append(d)
AG = pd.concat(rec)
AG.to_csv(RES / "alpaca_open_diff.csv")


def agree(v):
    ab = v.bp.abs()
    return dict(n=len(v), tick=v.tick.mean() * 100, b1=(ab <= 1).mean() * 100, b5=(ab <= 5).mean() * 100,
                b25=(ab > 25).mean() * 100, sd=v.bp.std(), mad=ab.mean(), q99=ab.quantile(0.99))


rows = []
for fam, nm in (("I", "iShares"), ("V", "Vanguard"), ("S", "SPDR")):
    v = AG[AG.fam == fam]
    rows.append(dict(group=nm, nf=v.t.nunique(), **agree(v)))
for yr in range(2016, 2024):
    rows.append(dict(group=str(yr), nf=AG.t.nunique(), **agree(AG[AG.year == yr])))
rows.append(dict(group="Extreme-open days", nf=AG.t.nunique(), **agree(AG[AG.ext == 1])))
rows.append(dict(group="Other days", nf=AG.t.nunique(), **agree(AG[AG.ext == 0])))
rows.append(dict(group="All", nf=AG.t.nunique(), **agree(AG)))
AGT = pd.DataFrame(rows)
AGT.to_csv(RES / "alpaca_agreement.csv", index=False)
print(AGT.round(2).to_string())

# ------------------------------------------------------------------ 3. session returns with Alpaca opens
IDXA = S.IDX[(S.IDX >= A0) & (S.IDX <= A1)]


def returns_with_open(t, which):
    y = pd.read_csv(S.DATA / f"{t}.csv", index_col=0, parse_dates=True).sort_index()
    y = y[~y.index.duplicated(keep="last")]
    o = OPEN_A[t].reindex(y.index) if which == "A" else y.Open
    cc = y["Adj Close"].pct_change()
    idr = y.Close / o - 1
    on = (1 + cc) / (1 + idr) - 1
    return pd.DataFrame({"on": on, "id": idr, "cc": cc}).reindex(IDXA)


RA = {w: {t: returns_with_open(t, w) for t in S.TICK} for w in ("Y", "A")}


def sp(w, ix, fam):
    g, v = S.STYLE[ix][fam]
    return pd.DataFrame({s: (RA[w][v][s] - RA[w][g][s]) * BP for s in ("on", "id", "cc")}, index=IDXA)


def smean(w, ix, fam, s):
    return pd.concat([sp(w, ix, j)[s] for j in S.sisters(ix, fam)], axis=1).mean(axis=1)


def hat3(w, funds):
    def po(a, b):
        r = RA[w]
        return -cov_t((r[a].on - r[b].on) * BP, (r[a].id - r[b].id) * BP)[0]
    a, b, c = funds
    sab, sac, sbc = po(a, b), po(a, c), po(b, c)
    return {a: (sab + sac - sbc) / 2, b: (sab + sbc - sac) / 2, c: (sac + sbc - sab) / 2}


rows = []
for ix, fam in S.SPREADS:
    rec = dict(index=ix, fam=fam)
    for w in ("Y", "A"):
        a = sp(w, ix, fam)
        x = S.same_test(a, smean(w, ix, fam, "id"), smean(w, ix, fam, "on"))
        rec.update({f"{k}_{w}": x[k] for k in ("rho_own", "rho_x", "s2e", "t_s2e", "b_iv", "t_iv", "b_ols")})
        # VaR overstatement (ratio of average VaRs), evaluation from 2017
        nA, dA, dB = a.on, a.id, smean(w, ix, fam, "id")
        raw = nA.rolling(S.WIN).var().shift(1)
        s2 = S.rolling_cov(nA, dB - dA)
        cor = (raw - s2).clip(lower=0.05 * raw)
        df = pd.DataFrame({"raw": raw, "cor": cor}).dropna()
        df = df[df.index >= "2017-01-01"]
        rec[f"var_{w}"] = np.sqrt(df.raw).mean() / np.sqrt(df.cor).mean() - 1
    rows.append(rec)
AT = pd.DataFrame(rows)

# fund-level opening noise (three-cornered hat) for the groups of three funds
noise = []
for gl, ix, fams in S.GROUPS:
    tick = list(fams.values())
    if len(tick) != 3:
        continue
    hy, ha = hat3("Y", tick), hat3("A", tick)
    for fam, t in fams.items():
        noise.append(dict(group=gl, t=t, fam=fam, sY=np.sqrt(max(hy[t], 0)), sA=np.sqrt(max(ha[t], 0))))
NZ = pd.DataFrame(noise)
# vendor discrepancy relative to the fund's opening noise
NZ["vend_sd"] = [AG[AG.t == t].bp.std() for t in NZ.t]
NZ.to_csv(RES / "alpaca_fund_noise.csv", index=False)
AT.to_csv(RES / "alpaca_tests.csv", index=False)
print(AT.round(3).to_string())
print(NZ.round(2).to_string())

# ------------------------------------------------------------------ tables
lines = []
for _, x in AGT.iterrows():
    if x.group in ("2016", "Extreme-open days", "All"):
        lines.append("\\midrule")
    nm = x.group
    lines.append(f"{nm} & {int(x.n):,} & {f(x.tick,1)} & {f(x.b5,1)} & {f(x.b25,2)} & {f(x.mad,2)} & {f(x.sd,1)} & {f(x.q99,1)} \\\\")
write_agree = table(
    "Agreement between the Yahoo Finance and the Alpaca SIP opening prices. Alpaca opens are daily opening prices from the consolidated (SIP) feed of the Alpaca Market Data API, put on the split-adjusted basis of the Yahoo data by removing the "
    + f"{NSPLIT_IN + NSPLIT_AFTER}"
    + " share splits that the raw Alpaca prices contain (identified as integer steps in the ratio of the two series). Same cent is the percentage of fund-days on which the two opens agree to within rounding to the cent; $\\leq 5$ bps and $> 25$ bps are the percentages of fund-days with an absolute difference of at most 5 bps and of more than 25 bps; Mean, s.d.\\ and 99th pct.\\ are the mean absolute difference, the standard deviation of the difference and the 99th percentile of the absolute difference, in bps. Extreme-open days are fund-days on which the Yahoo open equals the day's high or low. All 41 funds, 4 January 2016 to 29 December 2023.",
    "tab:alpaca_agree", "lCCCCCCC",
    " & & & \\multicolumn{2}{c}{\\textbf{Absolute difference}} & \\multicolumn{3}{c}{\\textbf{Difference (bps)}}\\\\\n"
    "\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\n"
    "\\textbf{Funds / year} & \\textbf{Fund-days} & \\textbf{Same cent (\\%)} & $\\boldsymbol{\\leq 5}$\\textbf{ bps (\\%)} & $\\boldsymbol{> 25}$\\textbf{ bps (\\%)} & \\textbf{Mean} & \\textbf{s.d.} & \\textbf{99th pct.}\\\\",
    lines, wide=False)
(TAB / "tab_alpaca_agree.tex").write_text(write_agree)


def sq(v):
    return f(np.sqrt(max(v, 0)), 1)


lines = []
for _, x in AT.iterrows():
    lines.append(f"{S.lab(x['index'], x.fam)} & {f(x.rho_own_Y)} & {f(x.rho_own_A)} & {f(x.rho_x_Y)} & {f(x.rho_x_A)} & "
                 f"{sq(x.s2e_Y)}{star(x.t_s2e_Y)} & {sq(x.s2e_A)}{star(x.t_s2e_A)} & {f(x.b_iv_Y)}{star(x.t_iv_Y)} & {f(x.b_iv_A)}{star(x.t_iv_A)} & "
                 f"{f(100*x.var_Y,0)} & {f(100*x.var_A,0)} \\\\")
m = AT.mean(numeric_only=True)
lines.append("\\midrule")
lines.append(f"Average & {f(m.rho_own_Y)} & {f(m.rho_own_A)} & {f(m.rho_x_Y)} & {f(m.rho_x_A)} & & & {f(m.b_iv_Y)} & {f(m.b_iv_A)} & {f(100*m.var_Y,0)} & {f(100*m.var_A,0)} \\\\")
(TAB / "tab_alpaca_tests.tex").write_text(table(
    "Main same-index results with Yahoo and with Alpaca SIP opening prices, 2016--2023. Each pair of columns reports the statistic computed from session returns based on the Yahoo opens (Y) and on the Alpaca SIP opens (A); closing prices and dividend-adjusted closes are from Yahoo in both cases, so the comparison isolates the opening price. Own is $\\rho(n_A, d_A)$, cross is $\\rho(n_A, \\bar d_B)$, $\\hat\\sigma_e$ is the square root of the opening-noise variance (bps), IV is the slope with instrument $\\bar n_B$, and VaR is the overstatement of the 99\\% overnight VaR by the raw relative to the opening-noise-corrected forecast, measured by the ratio of average VaRs (\\%), with 250-day rolling forecasts evaluated from January 2017. "
    + S.SIG + " Sample: 4 January 2016 to 29 December 2023.",
    "tab:alpaca_tests", "lCCCCCCCCCC",
    " & \\multicolumn{2}{c}{\\textbf{Own}} & \\multicolumn{2}{c}{\\textbf{Cross}} & \\multicolumn{2}{c}{$\\boldsymbol{\\hat\\sigma_e}$} & \\multicolumn{2}{c}{\\textbf{IV}} & \\multicolumn{2}{c}{\\textbf{VaR (\\%)}}\\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
    "\\textbf{Spread} & \\textbf{Y} & \\textbf{A} & \\textbf{Y} & \\textbf{A} & \\textbf{Y} & \\textbf{A} & \\textbf{Y} & \\textbf{A} & \\textbf{Y} & \\textbf{A}\\\\",
    lines))
print("alpaca validation done", NSPLIT_IN, NSPLIT_AFTER)
