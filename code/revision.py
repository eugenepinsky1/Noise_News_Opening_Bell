"""Part 3: additional analyses for the first revision (Risks, round 1).

Run after analysis.py and same_index.py (it imports both, which re-runs them).
Each block answers one reviewer point; tables are written to tables/ with the
reviewer's colour macro (\\XRev reviewer 1, \\YRev reviewer 2, \\ZRev reviewer 3).

  tab_ivdiag     first-stage strength, effective F, Anderson-Rubin sets (R1.5)
  tab_corrsens   sensitivity to correlated pricing errors across funds (R1.4)
  tab_validation vendor-data checks; tab_exdiv results without dividend days (R1.6)
  tab_spdr       SPDR/Vanguard vs iShares tracking by year; fig_spdr (R1.7)
  tab_fcsens     forecast evaluation: windows, horizons, EWMA, QLIKE (R1.8)
  tab_var        VaR: ratio of averages, median and mean daily ratios (R2.1)
  tab_backtest   VaR backtests against sister targets, Christoffersen, traffic light (R1.9, R2.3)
  tab_overid     two estimates of the efficient overnight variance (R2.2)
  tab_stress     calm vs stressed markets (R3.2); tab_breaks structural breaks (R3.2)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import analysis as L      # long sample (re-runs part 1)
import same_index as S    # same-index sample (re-runs part 2)

RES, TAB, FIG = S.RES, S.TAB, S.FIG
f, star, cov_t, nwv = S.f, S.star, S.cov_t, S.nw_var_mean
Z99 = stats.norm.ppf(0.99)
COLOR = {1: "RevisionMagenta", 2: "RevisionBlue", 3: "RevisionGreen"}
MAC = {1: "XRev", 2: "YRev", 3: "ZRev"}


def table(rev, caption, label, colspec, header, lines, wide=True, size="\\small", notes=None):
    """MDPI table whose caption and body are set in the colour of reviewer `rev`."""
    cap = f"\\{MAC[rev]}{{{caption}}}"
    body = S.table(cap, label, colspec, header, lines, wide=wide, size=size)
    body = body.replace("\\centering\n", f"\\centering\n\\color{{{COLOR[rev]}}}\n", 1)
    return body


def write(name, body):
    (TAB / f"{name}.tex").write_text(body)


SIG = S.SIG


def lab(ix, fam):
    return f"{S.INDEXNAME[ix]} {S.FAM[fam]}"


# ====================================================================== R1.5 IV diagnostics
def iv_diag(y, x, z, grid=np.arange(-3, 4.0001, 0.005)):
    m = pd.concat([y, x, z], axis=1).dropna()
    yy, xx, zz = (m.iloc[:, i].values for i in range(3))
    yc, xc, zc = yy - yy.mean(), xx - xx.mean(), zz - zz.mean()
    n = len(zc)
    pi = (zc @ xc) / (zc @ zc)
    g = zc * (xc - pi * zc)
    se = np.sqrt(nwv(g) * n ** 2) / (zc @ zc)
    F = (pi / se) ** 2                       # HAC-robust (effective) first-stage F, one instrument
    r2 = np.corrcoef(xc, zc)[0, 1] ** 2
    b = (zc @ yc) / (zc @ xc)
    # Anderson-Rubin: H0 b=b0 <=> Cov(z, y - b0 x) = 0, HAC t-test
    acc = []
    for b0 in grid:
        e = yc - b0 * xc
        q = zc * e
        t = q.mean() / np.sqrt(nwv(q))
        acc.append(abs(t) < 1.96)
    acc = np.array(acc)
    if acc.any():
        lo, hi = grid[acc].min(), grid[acc].max()
        bounded = not (acc[0] or acc[-1])
        contiguous = acc[np.argmax(acc):len(acc) - np.argmax(acc[::-1])].all()
    else:
        lo = hi = np.nan
        bounded, contiguous = True, True
    return dict(pi=pi, t_pi=pi / se, F=F, r2=r2, b=b, ar_lo=lo, ar_hi=hi, ar_bounded=bounded, ar_contig=contiguous)


rows = []
for seg, o, s in L.PAIRS:
    a, b = L.SP[(seg, o)], L.SP[(seg, s)]
    x = iv_diag(a.id, a.on, b.on)
    Fs = []
    for _, y0, y1 in L.SUBS:
        mm = (L.IDX.year >= y0) & (L.IDX.year <= y1)
        Fs.append(iv_diag(a.id[mm], a.on[mm], b.on[mm], grid=np.array([0.0]))["F"])
    x.update(sample="Long", spread=f"{L.label(seg, o)} (sister {L.label(seg, s)})", minF=min(Fs))
    rows.append(x)
for ix, fam in S.SPREADS:
    a = S.SP[(ix, fam)]
    nB, dB = S.sister_mean(ix, fam, "on"), S.sister_mean(ix, fam, "id")
    x = iv_diag(a.id, a.on, nB)
    Fs = []
    for _, y0, y1 in S.SUBS:
        mm = (S.YEARS >= y0) & (S.YEARS <= y1)
        Fs.append(iv_diag(a.id[mm], a.on[mm], nB[mm], grid=np.array([0.0]))["F"])
    x.update(sample="Same", spread=lab(ix, fam), minF=min(Fs))
    rows.append(x)
IVD = pd.DataFrame(rows)
IVD.to_csv(RES / "iv_diag.csv", index=False)


def arci(x):
    if not np.isfinite(x.ar_lo):
        return "empty"
    lo, hi = f(x.ar_lo), f(x.ar_hi)
    s = f"[{lo}, {hi}]"
    if not x.ar_bounded:
        s += "$^{\\dagger}$"
    return s


lines = []
for smp, title in [("Long", "Panel A: Russell and S\\&P sister spreads, 2001--2026"),
                   ("Same", "Panel B: same-index spreads, 2011--2026")]:
    lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for _, x in IVD[IVD["sample"] == smp].iterrows():
        nm = x.spread if smp == "Same" else x.spread.split(" (")[0]
        lines.append(f"{nm} & {f(x.pi)} & {f(x.F,0)} & {f(x.minF,0)} & {f(x.r2)} & {f(x.b)} & {arci(x)} \\\\")
    lines.append("\\midrule")
write("tab_ivdiag", table(
    1, "Instrument relevance and weak-instrument-robust inference. First stage is the slope of the overnight spread $n_A$ on the instrument, the sister overnight spread $n_B$ (Panel A) or the average same-index sister overnight spread $\\bar n_B$ (Panel B). Eff.\\ $F$ is the heteroskedasticity- and autocorrelation-robust first-stage $F$-statistic, which for a single instrument equals the effective $F$ of \\citet{MontielOleaPflueger2013}; Min.\\ $F$ is its smallest value across the subperiods of Tables~\\ref{tab:sub} and~\\ref{tab:samesub}. Partial $R^2$ is the squared correlation between $n_A$ and the instrument. AR 95\\% is the set of slopes $b_0$ not rejected at the 5\\% level by the Anderson--Rubin test of $\\operatorname{Cov}(z_t, d_{A,t} - b_0 n_{A,t}) = 0$ with Newey--West (10 lags) standard errors, evaluated on a grid from $-3$ to $4$; $^{\\dagger}$ the set reaches the edge of the grid. The 10\\% \\citet{StockYogo2005} threshold for a single instrument is $F = 16.4$, and the rule-of-thumb threshold is 10.",
    "tab:ivdiag", "lCCCCCc",
    "\\textbf{Spread} & \\textbf{First stage} & \\textbf{Eff.\\ $\\boldsymbol{F}$} & \\textbf{Min.\\ $\\boldsymbol{F}$} & \\textbf{Partial $\\boldsymbol{R^2}$} & \\textbf{IV slope} & \\textbf{AR 95\\%}\\\\",
    lines[:-1], wide=True, size="\\footnotesize"))
print("IV diag done")

# ====================================================================== R1.4 correlated errors
RHOS = [-0.25, 0.0, 0.25]


def solve_true(s2hat: dict, rho: float) -> dict:
    """sigma2_hat_k = sigma2_k - rho*sigma_k*mean_{j!=k} sigma_j  (equicorrelated opening errors)."""
    sig = {k: np.sqrt(max(v, 1e-6)) for k, v in s2hat.items()}
    for _ in range(500):
        new = {}
        for k in s2hat:
            others = np.mean([sig[j] for j in s2hat if j != k])
            # sigma^2 - rho*others*sigma - s2hat = 0  -> positive root
            bq, cq = -rho * others, -s2hat[k]
            disc = bq ** 2 - 4 * cq
            new[k] = (-bq + np.sqrt(max(disc, 0))) / 2
        if max(abs(new[k] - sig[k]) for k in sig) < 1e-10:
            sig = new
            break
        sig = new
    return sig


ST = pd.read_csv(RES / "same_test.csv")
rows = []
for ix in S.STYLE:
    fams = list(S.STYLE[ix])
    s2hat = {fam: ST[(ST["index"] == ix) & (ST.fam == fam)].s2e.iloc[0] for fam in fams}
    mom = {}
    for fam in fams:
        a = S.SP[(ix, fam)]
        nB, dB = S.sister_mean(ix, fam, "on"), S.sister_mean(ix, fam, "id")
        mom[fam] = dict(vn=a.on.var(), vd=a.id.var(), c=a.on.cov(a.id), cdn=a.id.cov(nB), cnn=a.on.cov(nB),
                        ols=a.on.cov(a.id) / a.on.var())

    def at(rho):
        sig = solve_true(s2hat, rho)
        out = {}
        for fam in fams:
            m = mom[fam]
            gam = rho * sig[fam] * np.mean([sig[j] for j in fams if j != fam])
            s2 = sig[fam] ** 2
            biv = (m["cdn"] + gam) / (m["cnn"] - gam)
            rho_c = (m["c"] + s2) / np.sqrt(max(m["vn"] - s2, 1e-9) * max(m["vd"] - s2, 1e-9))
            over = np.sqrt(m["vn"] / max(m["vn"] - s2, 1e-9)) - 1
            out[fam] = dict(sd=sig[fam], iv=biv, rho_c=rho_c, over=over)
        return out

    res = {rho: at(rho) for rho in RHOS}
    grid = np.arange(0, -0.951, -0.005)
    for fam in fams:
        rec = dict(index=ix, fam=fam, ols=mom[fam]["ols"])
        for rho in RHOS:
            for kk, v in res[rho][fam].items():
                rec[f"{kk}_{rho}"] = v
        # break-even (negative) correlation at which the IV slope falls to zero / to the OLS slope
        be0 = beO = np.nan
        for rho in grid:
            v = at(rho)[fam]["iv"]
            if np.isnan(be0) and v <= 0:
                be0 = rho
            if np.isnan(beO) and v <= mom[fam]["ols"]:
                beO = rho
                break
        rec["be0"], rec["beO"] = be0, beO
        # largest admissible positive correlation: implied efficient variances and Cov(n_A*, n_B*) stay positive
        rmax = 0.0
        for rho in np.arange(0, 0.951, 0.005):
            sig = solve_true(s2hat, rho)
            mm = mom[fam]
            gam = rho * sig[fam] * np.mean([sig[j] for j in fams if j != fam])
            if mm["vn"] - sig[fam] ** 2 > 0 and mm["vd"] - sig[fam] ** 2 > 0 and mm["cnn"] - gam > 0.25 * mm["cnn"]:
                rmax = rho
            else:
                break
        rec["rmax"] = rmax
        rows.append(rec)
CS = pd.DataFrame(rows)
CS.to_csv(RES / "corr_sensitivity.csv", index=False)


def be(v):
    return f(v) if np.isfinite(v) else "--"


lines = []
for _, x in CS.iterrows():
    ok25 = x.rmax >= 0.25
    na = "n.a."
    lines.append(f"{lab(x['index'], x.fam)} & {f(x['sd_-0.25'],1)} & {f(x['sd_0.0'],1)} & {f(x['sd_0.25'],1) if ok25 else na} & "
                 f"{f(x['iv_-0.25'])} & {f(x['iv_0.0'])} & {f(x['iv_0.25']) if ok25 else na} & {f(100*x['over_0.0'],0)} & {f(100*x['over_0.25'],0) if ok25 else na} & {f(x.rmax)} & {be(x.be0)} & {be(x.beO)} \\\\")
write("tab_corrsens", table(
    1, "Sensitivity to correlated opening errors across funds. The opening errors of the funds tracking the same pair of style indices are assumed to have a common pairwise correlation $\\rho_e$. The noise estimator then converges to $\\sigma^2_{e,A} - \\operatorname{Cov}(e_A, \\bar e_B)$, and the IV slope of the efficient spreads is recovered from the sample moments as $(\\widehat{\\operatorname{Cov}}(d_A, \\bar n_B) + \\operatorname{Cov}(e_A, \\bar e_B))/(\\widehat{\\operatorname{Cov}}(n_A, \\bar n_B) - \\operatorname{Cov}(e_A, \\bar e_B))$ (Appendix~\\ref{app:proofs}); the table reports the noise standard deviation $\\sigma_{e,A}$ (bps) and the IV slope implied by the sample moments of Table~\\ref{tab:same} under each value of $\\rho_e$, solving jointly for the funds of each index. Overstatement is $\\sqrt{\\operatorname{Var}(n_A)/(\\operatorname{Var}(n_A) - \\sigma^2_{e,A})} - 1$, the full-sample analogue of the VaR overstatement in Table~\\ref{tab:var}, in percent. Max.\\ $\\rho_e$ is the largest correlation, in steps of 0.005, for which the implied efficient overnight and intraday variances remain positive and the implied efficient covariance $\\operatorname{Cov}(n^*_A, \\bar n^*_B)$ remains above a quarter of its sample value; larger correlations are inconsistent with the sample moments, and n.a.\\ marks values of $\\rho_e$ above this bound. Break-even $\\rho_e$ is the (negative) correlation at which the implied IV slope falls to zero, or to the OLS slope of Table~\\ref{tab:same}, that is, the correlation needed for the efficient spread to show no continuation, or the full measured reversal; --: not reached for any $\\rho_e \\geq -0.95$.",
    "tab:corrsens", "lCCCCCCCCCCC",
    " & \\multicolumn{3}{c}{$\\boldsymbol{\\sigma_{e,A}}$\\textbf{ (bps)}} & \\multicolumn{3}{c}{\\textbf{IV slope}} & \\multicolumn{2}{c}{\\textbf{Overstatement (\\%)}} & & \\multicolumn{2}{c}{\\textbf{Break-even $\\boldsymbol{\\rho_e}$}}\\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\\cmidrule(lr){11-12}\n"
    "\\textbf{Spread} & $\\boldsymbol{\\rho_e{=}{-}0.25}$ & $\\boldsymbol{0}$ & $\\boldsymbol{0.25}$ & $\\boldsymbol{{-}0.25}$ & $\\boldsymbol{0}$ & $\\boldsymbol{0.25}$ & $\\boldsymbol{0}$ & $\\boldsymbol{0.25}$ & \\textbf{Max.\\ $\\boldsymbol{\\rho_e}$} & \\textbf{IV = 0} & \\textbf{IV = OLS}\\\\",
    lines, size="\\footnotesize"))

# common shocks: own and cross slopes on days when the fund AND a sister open at an extreme
panel = []
for k, (ix, fam) in enumerate(S.SPREADS):
    g, v = S.STYLE[ix][fam]
    extA = ((S.R[g].ext + S.R[v].ext) > 0)
    extB = pd.concat([((S.R[S.STYLE[ix][j][0]].ext + S.R[S.STYLE[ix][j][1]].ext) > 0) for j in S.sisters(ix, fam)], axis=1).any(axis=1)
    a, dB = S.SP[(ix, fam)], S.sister_mean(ix, fam, "id")
    df = pd.DataFrame({"pair": k, "n": a.on, "d": a.id, "dS": dB, "joint": (extA & extB).astype(float),
                       "onlyA": (extA & ~extB).astype(float)}, index=S.IDX)
    df["date"] = np.arange(len(df))
    panel.append(df)
P = pd.concat(panel).dropna().reset_index(drop=True)
import statsmodels.api as sm
cs_rows = []
for y in ("d", "dS"):
    X = pd.DataFrame({"n": P.n, "nJ": P.n * P.joint, "nA": P.n * P.onlyA, "J": P.joint, "A": P.onlyA}).join(
        pd.get_dummies(P.pair, prefix="p", drop_first=True, dtype=float))
    m = sm.OLS(P[y], sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": P.date})
    cs_rows.append(dict(y=y, b=m.params["n"], tb=m.tvalues["n"], cJ=m.params["nJ"], tJ=m.tvalues["nJ"],
                        cA=m.params["nA"], tA=m.tvalues["nA"], freqJ=P.joint.mean(), freqA=P.onlyA.mean()))
pd.DataFrame(cs_rows).to_csv(RES / "common_shock.csv", index=False)
print("corr sens done")

# ====================================================================== R1.6 data validation
FAMOF = {}
for ix in S.STYLE:
    for fam, (g, v) in S.STYLE[ix].items():
        FAMOF[g] = FAMOF[v] = fam
    for fam, t in S.BENCH[ix].items():
        FAMOF[t] = fam
for t in L.TICK:
    FAMOF.setdefault(t, "I")

val = []
EXDIV = {}
for t in sorted(FAMOF):
    d = pd.read_csv(S.DATA / f"{t}.csv", index_col=0, parse_dates=True).sort_index()
    d = d[(d.index >= "2001-09-04") & (d.index <= S.END)]
    tol = 1e-6
    o_out = ((d.Open > d.High * (1 + tol)) | (d.Open < d.Low * (1 - tol))).sum()
    c_out = ((d.Close > d.High * (1 + tol)) | (d.Close < d.Low * (1 - tol))).sum()
    nonpos = ((d[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)).sum()
    zvol = (d.Volume <= 0).sum()
    # dividend implied by the adjustment factor vs the reported cash dividend
    fac = d["Adj Close"] / d.Close
    implied = (fac.shift(-1) / fac - 1)            # factor jump on the day BEFORE the ex-date
    divs = d.Dividends.fillna(0)
    exd = divs[divs > 0].index
    EXDIV[t] = exd
    rep = (divs / d.Close.shift(1)).reindex(exd)   # reported dividend yield on ex-date
    imp = implied.shift(1).reindex(exd)            # implied yield on ex-date
    mism = ((imp - rep).abs() > 1e-4).sum()        # > 1 bp of price
    # jumps in the adjustment factor on non-dividend days (unexplained adjustments)
    nondiv = implied.shift(1).drop(exd, errors="ignore").abs()
    unexpl = (nondiv > 1e-4).sum()
    # large one-day close-to-close moves not matched by the same-index sisters are flagged elsewhere
    val.append(dict(t=t, fam=FAMOF[t], days=len(d), open_out=o_out, close_out=c_out, nonpos=nonpos, zvol=zvol,
                    nexd=len(exd), mism=mism, unexpl=unexpl, maxdev=float((imp - rep).abs().max()) * 1e4 if len(exd) else 0))
VAL = pd.DataFrame(val)
VAL.to_csv(RES / "validation.csv", index=False)
fam_order = [("I", "iShares (24 funds)"), ("V", "Vanguard (15 funds)"), ("S", "SPDR (8 funds)")]
lines = []
for fam, nm in fam_order:
    v = VAL[VAL.fam == fam]
    lines.append(f"{nm} & {v.days.sum():,} & {v.open_out.sum()} & {v.close_out.sum()} & {v.nonpos.sum()} & {v.zvol.sum()} & {v.nexd.sum():,} & {v.mism.sum()} & {v.unexpl.sum()} \\\\")
VALN = {fam: len(VAL[VAL.fam == fam]) for fam, _ in fam_order}
lines = [ln.replace("(24 funds)", f"({VALN['I']} funds)").replace("(15 funds)", f"({VALN['V']} funds)").replace("(8 funds)", f"({VALN['S']} funds)") for ln in lines]
write("tab_validation", table(
    1, "Internal consistency checks of the vendor data. Fund-days from the first trading day of each fund (or 4 September 2001) to 25 September 2026. Open (Close) outside range counts days on which the reported open (close) lies outside the reported low--high range; Non-positive counts days with a zero or negative price; Zero volume counts days without reported volume. Ex-dates is the number of dividend ex-dates. Mismatch counts ex-dates on which the dividend yield implied by the vendor's adjustment factor, $\\left(P^{adj}_t/C_t\\right)/\\left(P^{adj}_{t-1}/C_{t-1}\\right)$, differs from the reported cash dividend divided by the previous close by more than 1 bp; Unexplained counts non-dividend days on which the adjustment factor changes by more than 1 bp, which would indicate an unrecorded corporate action or a revision.",
    "tab:validation", "lCCCCCCCC",
    " & & \\multicolumn{2}{c}{\\textbf{Outside range}} & & & \\multicolumn{3}{c}{\\textbf{Dividend adjustment}}\\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){7-9}\n"
    "\\textbf{Family} & \\textbf{Fund-days} & \\textbf{Open} & \\textbf{Close} & \\textbf{Non-positive} & \\textbf{Zero volume} & \\textbf{Ex-dates} & \\textbf{Mismatch} & \\textbf{Unexplained}\\\\",
    lines, wide=True, size="\\small"))

# robustness: drop ex-dividend days (t-1, t, t+1) of any fund in the index group, and OHLC-anomaly days
rows = []
for ix, fam in S.SPREADS:
    a, dB = S.SP[(ix, fam)], S.sister_mean(ix, fam, "id")
    nB = S.sister_mean(ix, fam, "on")
    funds = [t for j in S.STYLE[ix] for t in S.STYLE[ix][j]]
    bad = pd.Series(False, index=S.IDX)
    for t in funds:
        ex = EXDIV[t]
        pos = S.IDX.searchsorted(ex)
        for p in pos:
            for q in (p - 1, p, p + 1):
                if 0 <= q < len(S.IDX):
                    bad.iloc[q] = True
    keep = ~bad
    zero = pd.Series(False, index=S.IDX)
    for t in funds:
        zero |= (S.R[t].dvol <= 0) | (S.R[t].stale > 0)
    base = S.same_test(a, dB, nB)
    ex = S.same_test(a[keep], dB[keep], nB[keep])
    zz = S.same_test(a[~zero], dB[~zero], nB[~zero])
    rows.append(dict(index=ix, fam=fam, share=bad.mean(), zshare=zero.mean(), own0=base["rho_own"], x0=base["rho_x"], s0=base["s2e"],
                     own1=ex["rho_own"], x1=ex["rho_x"], s1=ex["s2e"], ts1=ex["t_s2e"], iv1=ex["b_iv"], tiv1=ex["t_iv"],
                     own2=zz["rho_own"], x2=zz["rho_x"], s2=zz["s2e"], ts2=zz["t_s2e"]))
XD = pd.DataFrame(rows)
XD.to_csv(RES / "exdiv.csv", index=False)
lines = [f"{lab(x['index'], x.fam)} & {f(x.own0)} & {f(x.x0)} & {f(np.sqrt(max(x.s0,0)),1)} & {f(x.own1)} & {f(x.x1)} & {f(np.sqrt(max(x.s1,0)),1)}{star(x.ts1)} & {f(x.iv1)}{star(x.tiv1)} & {f(x.own2)} & {f(x.x2)} & {f(np.sqrt(max(x.s2,0)),1)}{star(x.ts2)} \\\\" for _, x in XD.iterrows()]
write("tab_exdiv", table(
    1, "Same-index results excluding dividend days. Baseline repeats Table~\\ref{tab:same}. The second panel drops the trading day before, the day of, and the day after every dividend ex-date of any of the style funds tracking the same pair of indices, which removes "
    + f"{100*XD.share.min():.0f}--{100*XD.share.max():.0f}" + "\\% of days. The third panel drops every day on which any of these funds has zero reported volume or a stale open, which removes "
    + f"{100*XD.zshare.min():.0f}--{100*XD.zshare.max():.0f}" + "\\% of days. Own is $\\rho(n_A, d_A)$, cross is $\\rho(n_A, \\bar d_B)$, $\\hat\\sigma_e$ is the square root of $\\hat\\sigma^2_e$ in bps, and IV is the slope with instrument $\\bar n_B$. " + SIG + " " + S.SAMPLE + ".",
    "tab:exdiv", "lCCCCCCCCCC",
    " & \\multicolumn{3}{c}{\\textbf{Baseline}} & \\multicolumn{4}{c}{\\textbf{Excluding ex-dividend windows}} & \\multicolumn{3}{c}{\\textbf{Excl.\\ zero-volume/stale days}}\\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-11}\n"
    "\\textbf{Spread} & \\textbf{Own} & \\textbf{Cross} & $\\boldsymbol{\\hat\\sigma_e}$ & \\textbf{Own} & \\textbf{Cross} & $\\boldsymbol{\\hat\\sigma_e}$ & \\textbf{IV} & \\textbf{Own} & \\textbf{Cross} & $\\boldsymbol{\\hat\\sigma_e}$\\\\",
    lines, wide=True, size="\\footnotesize"))
print("validation done")

# ====================================================================== R1.7 SPDR / Vanguard tracking vs iShares
SPX = ["S\\&P 500", "S\\&P 400", "S\\&P 600"]
rows = []
daily_te = {}
for ix in SPX:
    for j, kind in enumerate(("G", "V")):
        ti = S.STYLE[ix]["I"][j]
        for fam in ("S", "V"):
            tf = S.STYLE[ix][fam][j]
            ri, rf = S.RAW[ti], S.RAW[tf]
            idx = ri.index.intersection(rf.index)
            idx = idx[(idx >= "2006-01-01") & (idx <= S.END) & (idx != S.EXCL)]
            dif = (rf.cc.reindex(idx) - ri.cc.reindex(idx)) * S.BP
            don = (rf.on.reindex(idx) - ri.on.reindex(idx)) * S.BP
            did = (rf.id.reindex(idx) - ri.id.reindex(idx)) * S.BP
            daily_te[(ix, kind, fam)] = dif
            for y in sorted(set(idx.year)):
                m = idx.year == y
                if m.sum() < 120:
                    continue
                pi = (1 + ri.cc.reindex(idx)[m]).prod() - 1
                pf = (1 + rf.cc.reindex(idx)[m]).prod() - 1
                gi = (1 + ri.cc.reindex(idx)[m]).groupby(idx[m].month).prod()
                gf = (1 + rf.cc.reindex(idx)[m]).groupby(idx[m].month).prod()
                rows.append(dict(ix=ix, kind=kind, fam=fam, year=y, te=dif[m].std(), te_on=don[m].std(), te_id=did[m].std(),
                                 te_m=((gf - gi) * S.BP).std(),
                                 annual=abs(pf - pi) * 100, corr=ri.cc.reindex(idx)[m].corr(rf.cc.reindex(idx)[m])))
TR = pd.DataFrame(rows)
TR.to_csv(RES / "spdr_tracking.csv", index=False)
agg = TR.groupby(["fam", "year"]).agg(te=("te", "mean"), te_on=("te_on", "mean"), te_id=("te_id", "mean"),
                                      annual=("annual", "max"), te_m=("te_m", "mean"), rmin=("corr", "min")).reset_index()
lines = []
for y in range(2006, 2027):
    cells = []
    for fam in ("S", "V"):
        r = agg[(agg.fam == fam) & (agg.year == y)]
        if len(r):
            r = r.iloc[0]
            cells += [f(r.annual, 2), f(r.te_m, 1), f(r.te, 1), f(r.te_id, 1), f(r.te_on, 1)]
        else:
            cells += ["--"] * 5
    lab_y = f"{y}" + ("$^{\\ddagger}$" if y == 2026 else "")
    lines.append(f"{lab_y} & " + " & ".join(cells) + " \\\\")
    if y == 2010:
        lines.append("\\midrule")
write("tab_spdr", table(
    1, "Tracking of SPDR and Vanguard style funds relative to the iShares fund on the same S\\&P style index, by calendar year. For each of the six S\\&P 500, MidCap 400 and SmallCap 600 growth and value funds, Max $|\\Delta R|$ is the largest absolute difference in annual total return (percentage points); Month is the standard deviation of the difference in calendar-month total returns, and CC, Id and On are the standard deviations of the daily difference in close-to-close, intraday and overnight returns (bps), each averaged across the six funds. Monthly differences are hardly affected by transitory price errors and measure differences in the underlying portfolios; daily differences contain both. 24 August 2015 is excluded. According to the issuer's documentation, the SPDR style funds tracked Dow Jones U.S. Total Stock Market style indices until 17 December 2010 and the S\\&P style indices from that date \\citep{SSGA2026}; the Vanguard funds have tracked the S\\&P style indices since their launch in September 2010. $^{\\ddagger}$ To 25 September 2026.",
    "tab:spdr", "lCCCCCCCCCC",
    " & \\multicolumn{5}{c}{\\textbf{SPDR vs.\\ iShares}} & \\multicolumn{5}{c}{\\textbf{Vanguard vs.\\ iShares}}\\\\\n"
    "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"
    "\\textbf{Year} & \\textbf{Max $\\boldsymbol{|\\Delta R|}$} & \\textbf{Month} & \\textbf{CC} & \\textbf{Id} & \\textbf{On} & \\textbf{Max $\\boldsymbol{|\\Delta R|}$} & \\textbf{Month} & \\textbf{CC} & \\textbf{Id} & \\textbf{On}\\\\",
    lines, size="\\footnotesize"))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, ix in zip(axs, SPX):
    for j, (kind, ls_) in enumerate((("G", "-"), ("V", "--"))):
        ti = S.STYLE[ix]["I"][j]
        for fam, col in (("S", "#5b8c3a"), ("V", "#c55a11")):
            tf = S.STYLE[ix][fam][j]
            idx = S.RAW[ti].index.intersection(S.RAW[tf].index)
            idx = idx[(idx >= "2006-01-01") & (idx <= S.END)]
            # log total-return index, end points averaged over 5 days to damp single bad closing prints
            pi_ = np.log1p(S.RAW[ti].cc.reindex(idx).fillna(0)).cumsum().rolling(5).mean()
            pf_ = np.log1p(S.RAW[tf].cc.reindex(idx).fillna(0)).cumsum().rolling(5).mean()
            dd = (np.exp(pf_.diff(252)) - np.exp(pi_.diff(252))) * 100
            ax.plot(idx, dd.values, ls_, lw=0.8, color=col, label=f"{S.FAM[fam]} {'growth' if kind=='G' else 'value'}")
    ax.axvline(pd.Timestamp("2010-12-17"), color="grey", lw=0.8, ls=":")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_title(S.INDEXNAME[ix].replace("\\", "") + " style funds")
axs[0].set_ylabel("Trailing 1-year return minus iShares (pp)")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_spdr.pdf")
fig.savefig(FIG / "fig_spdr.png", dpi=150)
plt.close(fig)
print("spdr done")

# ====================================================================== R1.8 forecast sensitivity
def ewma(x, lam):
    return x.ewm(alpha=1 - lam, adjust=False).mean().shift(1)


def fc_eval(ix, fam, win=250, h=1, model="roll", lam=0.94):
    a = S.SP[(ix, fam)]
    nA, dA = a.on, a.id
    nB, dB = S.sister_mean(ix, fam, "on"), S.sister_mean(ix, fam, "id")
    nwin = 250 if model == "ewma" else win
    s2o = S.rolling_cov(nA, dB - dA, nwin)
    s2c = S.rolling_cov(dA.shift(1), nB - nA, nwin)
    if model == "roll":
        raw = nA.rolling(win).var().shift(1)
        cor = (raw - s2o - s2c).clip(lower=0.05 * raw)
    else:
        # EWMA: remove the rolling noise share of the variance (proportional correction)
        raw = ewma(nA ** 2, lam)
        share = ((s2o + s2c) / nA.rolling(250).var().shift(1)).clip(0, 0.95)
        cor = raw * (1 - share)
    proxy = nA * nB
    target = proxy.rolling(h).sum().shift(-(h - 1))       # sum of proxies over t..t+h-1
    df = pd.DataFrame({"raw": h * raw, "cor": h * cor, "y": target}).dropna()
    df = df[df.index >= "2012-01-01"]
    lags = max(S.LAGS, h)
    out = {}
    lr, lc = (df.y - df.raw) ** 2, (df.y - df.cor) ** 2
    qr, qc = df.y / df.raw + np.log(df.raw), df.y / df.cor + np.log(df.cor)
    for nm, l0, l1 in (("mse", lr, lc), ("qlike", qr, qc)):
        dd = (l0 - l1).values
        out[nm + "_ratio"] = l1.mean() / l0.mean() if nm == "mse" else np.nan
        out[nm + "_diff"] = dd.mean()
        out[nm + "_t"] = dd.mean() / np.sqrt(nwv(dd, lags))
    return out


SPECS = [("Baseline: rolling 250 days, $h=1$", dict()),
         ("Rolling 125 days", dict(win=125)),
         ("Rolling 500 days", dict(win=500)),
         ("Horizon $h=5$ days", dict(h=5)),
         ("Horizon $h=22$ days", dict(h=22)),
         ("EWMA, $\\lambda = 0.94$", dict(model="ewma", lam=0.94)),
         ("EWMA, $\\lambda = 0.97$", dict(model="ewma", lam=0.97))]
rows = []
for nm, kw in SPECS:
    for ix, fam in S.SPREADS:
        x = fc_eval(ix, fam, **kw)
        x.update(spec=nm, index=ix, fam=fam)
        rows.append(x)
FS = pd.DataFrame(rows)
FS.to_csv(RES / "forecast_sensitivity.csv", index=False)
lines = []
for nm, _ in SPECS:
    v = FS[FS.spec == nm]
    lines.append(f"{nm} & {(v.mse_t > 1.96).sum()} & {(v.mse_t < -1.96).sum()} & {f(v.mse_ratio.median())} & {f(v.mse_ratio.min())} & "
                 f"{(v.qlike_t > 1.96).sum()} & {(v.qlike_t < -1.96).sum()} \\\\")
write("tab_fcsens", table(
    1, "Sensitivity of the forecast comparison. Each row compares the raw forecast of the overnight spread variance with the forecast corrected for opening and closing noise (Full in Table~\\ref{tab:forecast}) for the 13 same-index spreads. Forecasts for day $t$ use data up to day $t-1$ only and are updated daily. Rolling forecasts use the sample variance of the previous $w$ days; EWMA forecasts use the exponentially weighted mean of squared overnight spreads \\citep{RiskMetrics1996}, multiplied by one minus the 250-day rolling noise share of the overnight variance. For horizon $h$, the forecast is $h$ times the one-day forecast and the target is the sum of the proxies $n_{A,s}\\bar n_{B,s}$ for $s = t, \\dots, t+h-1$; loss differentials then overlap, and Diebold--Mariano statistics use Newey--West standard errors with $\\max(10, h)$ lags. MSE is squared-error loss and QLIKE is $y/\\hat h + \\log \\hat h$; both are robust to noise in the proxy \\citep{Patton2011}. Better (worse) counts spreads for which the corrected forecast has significantly lower (higher) loss at the 5\\% level; MSE ratio is the loss of the corrected forecast relative to the raw forecast. Evaluation from January 2012.",
    "tab:fcsens", "lCCCCCC",
    " & \\multicolumn{4}{c}{\\textbf{MSE}} & \\multicolumn{2}{c}{\\textbf{QLIKE}}\\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
    "\\textbf{Specification} & \\textbf{Better} & \\textbf{Worse} & \\textbf{Median ratio} & \\textbf{Min.\\ ratio} & \\textbf{Better} & \\textbf{Worse}\\\\",
    lines, wide=False, size="\\footnotesize"))
print("forecast sens done")

# ====================================================================== R2.1 VaR overstatement measures
rows = []
for ix, fam in S.SPREADS:
    df = S.FC[(ix, fam)]
    a = S.SP[(ix, fam)]
    nB, dB = S.sister_mean(ix, fam, "on"), S.sister_mean(ix, fam, "id")
    nA = a.on.reindex(df.index)
    s2r = S.rolling_cov(a.on, dB - a.id).reindex(df.index)
    floor = ((df.raw - s2r) < 0.05 * df.raw)
    vr, vc = Z99 * np.sqrt(df.raw), Z99 * np.sqrt(df.cor)
    ratio = vr / vc - 1
    rec = dict(index=ix, fam=fam, n=len(df), var_raw=vr.mean(), var_cor=vc.mean(),
               r_avg=vr.mean() / vc.mean() - 1, r_med=ratio.median(), r_mean=ratio.mean(), floor=floor.mean(),
               r_mean_nofloor=ratio[~floor].mean())
    # alternative floor at 25% of raw variance
    vc25 = Z99 * np.sqrt((df.raw - s2r).clip(lower=0.25 * df.raw))
    rec["r_avg25"] = vr.mean() / vc25.mean() - 1
    for tag, v in (("raw", vr), ("cor", vc)):
        x = int(((-nA > v) | (nA > v)).sum())
        rec[f"{tag}_exc"] = x / len(df) / 2 * 100
    rows.append(rec)
VT = pd.DataFrame(rows)
VT["liq"] = VT.fam == "I"
VT.to_csv(RES / "var_revised.csv", index=False)
pooled = VT.var_raw.sum() / VT.var_cor.sum() - 1
lines = [f"{lab(x['index'], x.fam)} & {f(x.var_raw,0)} & {f(x.var_cor,0)} & {f(100*x.r_avg,0)} & {f(100*x.r_med,0)} & {f(100*x.r_mean,0)} & {f(100*x.floor,1)} & {f(x.raw_exc)} & {f(x.cor_exc)} \\\\" for _, x in VT.iterrows()]
avg = VT.mean(numeric_only=True)
lines.append("\\midrule")
lines.append(f"Average & {f(avg.var_raw,0)} & {f(avg.var_cor,0)} & {f(100*avg.r_avg,0)} & {f(100*avg.r_med,0)} & {f(100*avg.r_mean,0)} & {f(100*avg.floor,1)} & {f(avg.raw_exc)} & {f(avg.cor_exc)} \\\\")
lines.append(f"Pooled & & & {f(100*pooled,0)} & & & & & \\\\")
iv = VT[VT.liq]
lines.append(f"Most liquid fund per index & {f(iv.var_raw.mean(),0)} & {f(iv.var_cor.mean(),0)} & {f(100*iv.r_avg.mean(),0)} & {f(100*iv.r_med.mean(),0)} & {f(100*iv.r_mean.mean(),0)} & {f(100*iv.floor.mean(),1)} & {f(iv.raw_exc.mean())} & {f(iv.cor_exc.mean())} \\\\")
write("tab_var", table(
    2, "Overnight value-at-risk of style-spread positions. Each day, a Gaussian 99\\% VaR for the next overnight spread, $2.326\\,\\hat\\sigma_t$, is computed from the raw or the opening-noise-corrected 250-day variance forecast of Table~\\ref{tab:forecast} (Section~\\ref{sec:riskmethods}). VaR columns report averages in basis points of the notional of one leg. Overstatement is the percentage by which the raw VaR exceeds the corrected VaR, measured as the ratio of the average VaRs (Avg.), the median of the daily ratios (Med.) or the mean of the daily ratios (Mean). The corrected variance is floored at 5\\% of the raw variance; Floor is the percentage of days on which the floor binds, on which the daily ratio equals $1/\\sqrt{0.05} - 1 = 347\\%$. Exceedances are the percentage of position-days, for long and short spread positions, on which the fund's own reported overnight spread $n_A$ falls beyond the VaR (nominal: 1\\%); Table~\\ref{tab:backtest} reports backtests against sister targets. Pooled is the ratio of the sums of average VaRs; the most liquid fund on every index is the iShares fund. " + S.SAMPLE + "; evaluation from January 2012.",
    "tab:var", "lCCCCCCCC",
    " & \\multicolumn{2}{c}{\\textbf{99\\% VaR (bps)}} & \\multicolumn{3}{c}{\\textbf{Overstatement (\\%)}} & & \\multicolumn{2}{c}{\\textbf{Exceed.\\ vs.\\ $\\boldsymbol{n_A}$ (\\%)}}\\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){8-9}\n"
    "\\textbf{Spread} & \\textbf{Raw} & \\textbf{Corr.} & \\textbf{Avg.} & \\textbf{Med.} & \\textbf{Mean} & \\textbf{Floor (\\%)} & \\textbf{Raw} & \\textbf{Corr.}\\\\",
    lines, wide=True, size="\\footnotesize"))
print("var done", pooled)

# ====================================================================== R1.9 / R2.3 backtests vs sister targets
def christoffersen(hits: np.ndarray, p=0.01):
    h = hits.astype(int)
    n = len(h)
    x = h.sum()
    lr_uc = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - ((n - x) * np.log(1 - x / n) + x * np.log(x / n))) if 0 < x < n else -2 * n * np.log(1 - p)
    h0, h1 = h[:-1], h[1:]
    n00 = ((h0 == 0) & (h1 == 0)).sum(); n01 = ((h0 == 0) & (h1 == 1)).sum()
    n10 = ((h0 == 1) & (h1 == 0)).sum(); n11 = ((h0 == 1) & (h1 == 1)).sum()
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p1 = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(a, k):
        return 0 if k == 0 else k * np.log(a) if a > 0 else 0
    lr_ind = -2 * (ll(1 - p1, n00 + n10) + ll(p1, n01 + n11) - ll(1 - p01, n00) - ll(p01, n01) - ll(1 - p11, n10) - ll(p11, n11))
    return 1 - stats.chi2.cdf(lr_uc, 1), 1 - stats.chi2.cdf(lr_ind, 1), 1 - stats.chi2.cdf(lr_uc + lr_ind, 2)


def traffic(hits: pd.Series):
    """Basel traffic light on calendar years with >= 200 days: share of position-years yellow (5-9) and red (>=10)."""
    yr = hits.groupby(hits.index.year)
    cnt = yr.sum()[yr.size() >= 200]
    return (cnt.between(5, 9)).mean(), (cnt >= 10).mean(), len(cnt)


rows = []
for ix, fam in S.SPREADS:
    df = S.FC[(ix, fam)]
    a = S.SP[(ix, fam)]
    nB = S.sister_mean(ix, fam, "on")
    # least-noisy sister: smallest same-index noise estimate among the sisters
    sis = S.sisters(ix, fam)
    nl_fam = min(sis, key=lambda j: ST[(ST["index"] == ix) & (ST.fam == j)].s2e.iloc[0])
    nL = S.SP[(ix, nl_fam)].on
    # rolling noise variance of the target itself: Var(nbar_B) - Cov(n_A, nbar_B)
    tnoise = (nB.rolling(S.WIN).var().shift(1) - S.rolling_cov(a.on, nB)).clip(lower=0)
    vr, vc = Z99 * np.sqrt(df.raw), Z99 * np.sqrt(df.cor)
    vct = Z99 * np.sqrt(df.cor + tnoise.reindex(df.index))
    rec = dict(index=ix, fam=fam, nl=nl_fam)
    for tgt_nm, tgt in (("own", a.on), ("bar", nB), ("low", nL)):
        y = tgt.reindex(df.index)
        for vnm, v in (("raw", vr), ("cor", vc), ("cort", vct)):
            if vnm == "cort" and tgt_nm != "bar":
                continue
            lo, sh = (-y > v), (y > v)
            rec[f"{tgt_nm}_{vnm}"] = (lo.mean() + sh.mean()) / 2 * 100
            if (tgt_nm, vnm) in (("bar", "cor"), ("bar", "cort"), ("own", "raw"), ("own", "cor")):
                pl = christoffersen(lo.values)
                ps = christoffersen(sh.values)
                rec[f"{tgt_nm}_{vnm}_puc"] = min(pl[0], ps[0])
                rec[f"{tgt_nm}_{vnm}_pind"] = min(pl[1], ps[1])
                yl, rl, ny = traffic(lo.astype(int))
                ys, rs, _ = traffic(sh.astype(int))
                rec[f"{tgt_nm}_{vnm}_red"] = (rl + rs) / 2
                rec[f"{tgt_nm}_{vnm}_yel"] = (yl + ys) / 2
    rows.append(rec)
BT = pd.DataFrame(rows)
BT.to_csv(RES / "backtest.csv", index=False)
lines = []
for _, x in BT.iterrows():
    lines.append(f"{lab(x['index'], x.fam)} & {f(x.own_raw)} & {f(x.own_cor)} & {f(x.bar_raw)} & {f(x.bar_cor)} & {f(x.bar_cort)} & {f(x.low_raw)} & {f(x.low_cor)} & "
                 f"{f(100*x.own_raw_red,0)} & {f(100*x.bar_cort_red,0)} \\\\")
m = BT.mean(numeric_only=True)
lines.append("\\midrule")
lines.append(f"Average & {f(m.own_raw)} & {f(m.own_cor)} & {f(m.bar_raw)} & {f(m.bar_cor)} & {f(m.bar_cort)} & {f(m.low_raw)} & {f(m.low_cor)} & {f(100*m.own_raw_red,0)} & {f(100*m.bar_cort_red,0)} \\\\")
write("tab_backtest", table(
    2, "VaR backtests against own and sister targets. Exceedance rates (\\%, average of long and short positions; nominal 1\\%) of the raw and the opening-noise-corrected 99\\% Gaussian VaR of spread $A$ (Table~\\ref{tab:var}) against three outcomes: the fund's own reported overnight spread $n_A$, realized by a position traded at its own opening price; the average overnight spread of the same-index sisters $\\bar n_B$; and the overnight spread $n_L$ of the least noisy sister. The sister targets share the efficient overnight spread of $A$ but not its opening error, and approximate the outcome of a position whose overnight value is marked at a noise-free price. Corr.+$\\eta_B$ adds to the corrected variance the rolling noise variance of the target, $\\widehat{\\operatorname{Var}}(\\bar n_B) - \\widehat{\\operatorname{Cov}}(n_A, \\bar n_B)$, so that the VaR refers to the target's own distribution. Red is the percentage of position-years (calendar years 2012--2025 and January--September 2026) with ten or more exceedances, the red zone of the Basel traffic-light test. Evaluation from January 2012.",
    "tab:backtest", "lCCCCCCCCC",
    " & \\multicolumn{2}{c}{\\textbf{Target $\\boldsymbol{n_A}$}} & \\multicolumn{3}{c}{\\textbf{Target $\\boldsymbol{\\bar n_B}$}} & \\multicolumn{2}{c}{\\textbf{Target $\\boldsymbol{n_L}$}} & \\multicolumn{2}{c}{\\textbf{Red zone (\\%)}}\\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
    "\\textbf{Spread} & \\textbf{Raw} & \\textbf{Corr.} & \\textbf{Raw} & \\textbf{Corr.} & \\textbf{Corr.+$\\boldsymbol{\\eta_B}$} & \\textbf{Raw} & \\textbf{Corr.} & \\textbf{Raw vs.\\ $\\boldsymbol{n_A}$} & \\textbf{Corr.+$\\boldsymbol{\\eta_B}$ vs.\\ $\\boldsymbol{\\bar n_B}$}\\\\",
    lines, wide=True, size="\\footnotesize"))
print("backtest done")

# ====================================================================== R2.2 two estimates of the efficient overnight variance
def overid(nA, dA, nB, dB, keep=None, wins=False):
    m = pd.concat([nA, dA, nB, dB, dA.shift(1)], axis=1)
    if keep is not None:
        m = m[keep]
    m = m.dropna()
    m.columns = ["n", "d", "nb", "db", "dl"]
    if wins:
        m = m.apply(lambda s: s.clip(s.quantile(0.005), s.quantile(0.995)))
    c = m - m.mean()
    var_n = (c.n * c.n).mean()
    s2e = (c.n * (c.db - c.d)).mean()
    s2u = (c.dl * (c.nb - c.n)).mean()
    cross = (c.n * c.nb).mean()
    z = c.n * c.n - c.n * (c.db - c.d) - c.dl * (c.nb - c.n) - c.n * c.nb
    return dict(var_n=var_n, s2e=s2e, s2u=s2u, full=var_n - s2e - s2u, cross=cross, diff=z.mean(),
                t=z.mean() / np.sqrt(nwv(z.values)))


rows = []
for ix, fam in S.SPREADS:
    a = S.SP[(ix, fam)]
    args = (a.on, a.id, S.sister_mean(ix, fam, "on"), S.sister_mean(ix, fam, "id"))
    base = overid(*args)
    w = overid(*args, wins=True)
    late = overid(*args, keep=pd.Series(S.YEARS >= 2021, index=S.IDX))
    early = overid(*args, keep=pd.Series(S.YEARS <= 2015, index=S.IDX))
    rec = dict(index=ix, fam=fam, **base)
    for tag, x in (("w", w), ("late", late), ("early", early)):
        rec[f"ratio_{tag}"] = x["full"] / x["cross"]
        rec[f"t_{tag}"] = x["t"]
    rec["ratio"] = base["full"] / base["cross"]
    rows.append(rec)
OV = pd.DataFrame(rows)
OV.to_csv(RES / "overid.csv", index=False)
lines = [f"{lab(x['index'], x.fam)} & {f(x.var_n,0)} & {f(x.s2e,0)} & {f(x.s2u,0)} & {f(x.full,0)} & {f(x.cross,0)} & {f(x.ratio)} & {f(x.t)}{star(x.t)} & "
         f"{f(x.ratio_early)} & {f(x.t_early)}{star(x.t_early)} & {f(x.ratio_late)} & {f(x.t_late)}{star(x.t_late)} \\\\"
         for _, x in OV.iterrows()]
write("tab_overid", table(
    2, "Two estimates of the efficient overnight variance. Under the measurement model, the variance of the overnight spread net of opening and closing noise, $\\widehat{\\operatorname{Var}}(n_A) - \\hat\\sigma^2_e - \\hat\\sigma^2_u$ (Fully corrected), and the cross-family covariance $\\widehat{\\operatorname{Cov}}(n_A, \\bar n_B)$ (Cross) both estimate $\\operatorname{Var}(n^*_A)$, whether or not the errors of different funds are correlated (Appendix~\\ref{app:proofs}), so their ratio should be one. $\\hat\\sigma^2_e = \\widehat{\\operatorname{Cov}}(n_{A,t}, \\bar d_{B,t} - d_{A,t})$ and $\\hat\\sigma^2_u = \\widehat{\\operatorname{Cov}}(d_{A,t-1}, \\bar n_{B,t} - n_{A,t})$; moments in squared bps. $t$ is the Newey--West (10 lags) $t$-statistic of the difference between the two estimates, computed from the time series of the corresponding cross-products. The remaining columns repeat the ratio and the test in 2011--2015 and in 2021 to 25 September 2026; results with spreads winsorized at the 0.5th and 99.5th percentiles are in the replication package. " + SIG + " " + S.SAMPLE + ".",
    "tab:overid", "lCCCCCCCCCCC",
    " & & & & \\multicolumn{2}{c}{\\textbf{Efficient variance}} & \\multicolumn{2}{c}{\\textbf{Full sample}} & \\multicolumn{2}{c}{\\textbf{2011--2015}} & \\multicolumn{2}{c}{\\textbf{2021--2026}}\\\\\n"
    "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\n"
    "\\textbf{Spread} & $\\boldsymbol{\\widehat{\\operatorname{Var}}(n_A)}$ & $\\boldsymbol{\\hat\\sigma^2_e}$ & $\\boldsymbol{\\hat\\sigma^2_u}$ & \\textbf{Fully corr.} & \\textbf{Cross} & \\textbf{Ratio} & $\\boldsymbol{t}$ & \\textbf{Ratio} & $\\boldsymbol{t}$ & \\textbf{Ratio} & $\\boldsymbol{t}$\\\\",
    lines, wide=True, size="\\footnotesize"))
print("overid done")

# ====================================================================== R3.2 stressed vs calm markets
def stress_flag(idx, ivv_cc):
    vol = ivv_cc.rolling(21).std().shift(1) * np.sqrt(252) * 100     # known at t-1
    vol = vol.reindex(idx)
    q = vol.quantile(0.8)
    return vol > q, q


def regime_stats(n, d, dS, m):
    co = n[m].corr(d[m]); cx = n[m].corr(dS[m])
    s2 = cov_t(n[m], dS[m] - d[m])[0]
    return co, cx, s2, s2 / n[m].var()


def diff_t(n, d, dS, flag):
    """HAC t for the difference in mean of the noise product between regimes (demeaned within regime)."""
    zz = pd.Series(np.nan, index=n.index)
    for mm in (flag, ~flag):
        nn, yy = n[mm], (dS - d)[mm]
        zz[mm] = (nn - nn.mean()) * (yy - yy.mean())
    D = flag.astype(float).values
    zv = zz.values
    ok = np.isfinite(zv)
    zv, D = zv[ok], D[ok]
    Dc = D - D.mean()
    b = (Dc @ (zv - zv.mean())) / (Dc @ Dc)
    e = zv - zv.mean() - b * Dc
    g = Dc * e
    se = np.sqrt(nwv(g) * len(g) ** 2) / (Dc @ Dc)
    return b, b / se


rows = []
flagL, qL = stress_flag(L.IDX, L.R["IVV"].cc)
crisis = ((L.IDX >= "2008-09-01") & (L.IDX <= "2009-06-30")) | ((L.IDX >= "2020-02-15") & (L.IDX <= "2020-06-30"))
crisis = pd.Series(crisis, index=L.IDX)
for seg, o, s in L.PAIRS:
    a, b = L.SP[(seg, o)], L.SP[(seg, s)]
    rec = dict(sample="Long", spread=L.label(seg, o))
    ok = flagL.notna() & L.IDX.isin(flagL.index)
    for nm, mm in (("calm", ~flagL), ("stress", flagL), ("crisis", crisis)):
        rec.update(dict(zip([f"{nm}_own", f"{nm}_x", f"{nm}_s2", f"{nm}_sh"], regime_stats(a.on, a.id, b.id, mm.values))))
        rec[f"{nm}_tx"] = cov_t(a.on[mm.values], b.id[mm.values])[1]
        rec[f"{nm}_town"] = cov_t(a.on[mm.values], a.id[mm.values])[1]
    rec["d"], rec["t"] = diff_t(a.on, a.id, b.id, flagL.fillna(False))
    rows.append(rec)
flagS, qS = stress_flag(S.IDX, S.RAW["IVV"].cc)
for ix, fam in S.SPREADS:
    a, dB = S.SP[(ix, fam)], S.sister_mean(ix, fam, "id")
    rec = dict(sample="Same", spread=lab(ix, fam))
    for nm, mm in (("calm", ~flagS), ("stress", flagS)):
        rec.update(dict(zip([f"{nm}_own", f"{nm}_x", f"{nm}_s2", f"{nm}_sh"], regime_stats(a.on, a.id, dB, mm.values))))
        rec[f"{nm}_tx"] = cov_t(a.on[mm.values], dB[mm.values])[1]
        rec[f"{nm}_town"] = cov_t(a.on[mm.values], a.id[mm.values])[1]
    covid = pd.Series((S.IDX >= "2020-02-15") & (S.IDX <= "2020-06-30"), index=S.IDX)
    rec.update(dict(zip(["crisis_own", "crisis_x", "crisis_s2", "crisis_sh"], regime_stats(a.on, a.id, dB, covid.values))))
    rec["crisis_tx"] = cov_t(a.on[covid.values], dB[covid.values])[1]
    rec["crisis_town"] = cov_t(a.on[covid.values], a.id[covid.values])[1]
    rec["d"], rec["t"] = diff_t(a.on, a.id, dB, flagS.fillna(False))
    rows.append(rec)
SX = pd.DataFrame(rows)
SX.to_csv(RES / "stress.csv", index=False)


def sdq(v):
    return f(np.sqrt(max(v, 0)), 1) if np.isfinite(v) else "--"


lines = []
for smp, title in [("Long", "Panel A: Russell and S\\&P sister spreads, 2001--2026"),
                   ("Same", "Panel B: same-index spreads, 2011--2026")]:
    lines.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for _, x in SX[SX["sample"] == smp].iterrows():
        cr = f"{f(x.crisis_own)}{star(x.crisis_town)} & {f(x.crisis_x)}{star(x.crisis_tx)}"
        lines.append(f"{x.spread} & {f(x.calm_own)}{star(x.calm_town)} & {f(x.calm_x)}{star(x.calm_tx)} & {sdq(x.calm_s2)} & {f(x.stress_own)}{star(x.stress_town)} & {f(x.stress_x)}{star(x.stress_tx)} & {sdq(x.stress_s2)} & {f(x.t)}{star(x.t)} & {cr} \\\\")
    lines.append("\\midrule")
write("tab_stress", table(
    3, "Calm and stressed markets. A day is stressed if the annualized volatility of the daily S\\&P 500 ETF (IVV) return over the previous 21 trading days exceeds the 80th percentile of its distribution over the sample ("
    + f"{qL:.1f}\\% in Panel A and {qS:.1f}\\% in Panel B" + "), which uses only information available before the open; all other days are calm. Own is $\\rho(n_A, d_A)$, cross is $\\rho(n_A, d_B)$ or $\\rho(n_A, \\bar d_B)$, and $\\hat\\sigma_e$ is the square root of the noise variance estimate (bps). Stars on correlations refer to the Newey--West $t$-statistic of the corresponding covariance; $t$(diff.) is the Newey--West $t$-statistic for the difference in $\\hat\\sigma^2_e$ between stressed and calm days. Crisis windows are 1 September 2008 to 30 June 2009 and 15 February to 30 June 2020 in Panel A, and 15 February to 30 June 2020 in Panel B. " + SIG,
    "tab:stress", "lCCCCCCCCC",
    " & \\multicolumn{3}{c}{\\textbf{Calm}} & \\multicolumn{3}{c}{\\textbf{Stressed}} & & \\multicolumn{2}{c}{\\textbf{Crisis windows}}\\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){9-10}\n"
    "\\textbf{Spread} & \\textbf{Own} & \\textbf{Cross} & $\\boldsymbol{\\hat\\sigma_e}$ & \\textbf{Own} & \\textbf{Cross} & $\\boldsymbol{\\hat\\sigma_e}$ & $\\boldsymbol{t}$\\textbf{(diff.)} & \\textbf{Own} & \\textbf{Cross}\\\\",
    lines[:-1], wide=True, size="\\footnotesize"))
print("stress done")


# ====================================================================== R3.2 structural breaks (sup-Wald, Andrews 1993)
def sup_wald(z: np.ndarray, dates, trim=0.15, step=5):
    z = np.asarray(z, float)
    n = len(z)
    best = (-np.inf, None, None, None)
    for k in range(int(trim * n), int((1 - trim) * n), step):
        D = np.zeros(n); D[k:] = 1
        Dc = D - D.mean()
        b = (Dc @ (z - z.mean())) / (Dc @ Dc)
        e = z - z.mean() - b * Dc
        g = Dc * e
        se = np.sqrt(nwv(g) * n ** 2) / (Dc @ Dc)
        w = (b / se) ** 2
        if w > best[0]:
            best = (w, dates[k], z[:k].mean(), z[k:].mean())
    return best


CV5, CV1 = 8.68, 12.16       # Andrews (1993, 2003), one restriction, 15% trimming
rows = []
for seg, o, s in L.PAIRS:
    a, b = L.SP[(seg, o)], L.SP[(seg, s)]
    m = pd.concat([a.on, a.id, b.id], axis=1).dropna(); m.columns = ["n", "d", "dS"]
    c = m - m.mean()
    zN = (c.n * (c.dS - c.d)).values
    zX = (c.n * c.dS).values
    wN = sup_wald(zN, m.index); wX = sup_wald(zX, m.index)
    rows.append(dict(sample="Long", spread=L.label(seg, o), wN=wN[0], dN=wN[1], preN=wN[2], postN=wN[3],
                     wX=wX[0], dX=wX[1], preX=wX[2], postX=wX[3]))
for ix, fam in S.SPREADS:
    a, dB = S.SP[(ix, fam)], S.sister_mean(ix, fam, "id")
    m = pd.concat([a.on, a.id, dB], axis=1).dropna(); m.columns = ["n", "d", "dS"]
    c = m - m.mean()
    wN = sup_wald((c.n * (c.dS - c.d)).values, m.index); wX = sup_wald((c.n * c.dS).values, m.index)
    rows.append(dict(sample="Same", spread=lab(ix, fam), wN=wN[0], dN=wN[1], preN=wN[2], postN=wN[3],
                     wX=wX[0], dX=wX[1], preX=wX[2], postX=wX[3]))
BR = pd.DataFrame(rows)
BR.to_csv(RES / "breaks.csv", index=False)


def bstar(w):
    return "$^{***}$" if w > CV1 else "$^{**}$" if w > CV5 else "$^{*}$" if w > 7.12 else ""


def sdp(v):
    return f(np.sign(v) * np.sqrt(abs(v)), 1)


lines = []
for smp, title in [("Long", "Panel A: Russell and S\\&P sister spreads, 2001--2026"),
                   ("Same", "Panel B: same-index spreads, 2011--2026")]:
    lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for _, x in BR[BR["sample"] == smp].iterrows():
        lines.append(f"{x.spread} & {f(x.wN,1)}{bstar(x.wN)} & {pd.Timestamp(x.dN):%b %Y} & {sdp(x.preN)} & {sdp(x.postN)} & "
                     f"{f(x.wX,1)}{bstar(x.wX)} & {pd.Timestamp(x.dX):%b %Y} & {f(x.preX,0)} & {f(x.postX,0)} \\\\")
    lines.append("\\midrule")
write("tab_breaks", table(
    3, "Structural-break tests. Sup-Wald statistics \\citep{Andrews1993} for a single break in the mean of the daily cross-product series whose means are the noise variance $\\hat\\sigma^2_e$ (noise) and the cross covariance $\\widehat{\\operatorname{Cov}}(n_A, d_B)$ or $\\widehat{\\operatorname{Cov}}(n_A, \\bar d_B)$ (cross), with Newey--West (10 lags) variances, candidate break dates every five trading days and 15\\% trimming. Date is the estimated break date; Before and After are the noise standard deviations (bps, signed square roots) or the cross covariances (bps$^2$) on either side of it. Critical values for one restriction \\citep{Andrews2003}: 7.12 (10\\%, $^{*}$), 8.68 (5\\%, $^{**}$), 12.16 (1\\%, $^{***}$).",
    "tab:breaks", "lCcCCCcCC",
    " & \\multicolumn{4}{c}{\\textbf{Noise variance}} & \\multicolumn{4}{c}{\\textbf{Cross covariance}}\\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
    "\\textbf{Spread} & \\textbf{Sup-Wald} & \\textbf{Date} & \\textbf{Before} & \\textbf{After} & \\textbf{Sup-Wald} & \\textbf{Date} & \\textbf{Before} & \\textbf{After}\\\\",
    lines[:-1], wide=True, size="\\footnotesize"))
print("breaks done")
print("revision done")
