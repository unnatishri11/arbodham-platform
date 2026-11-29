import os, re, json, glob, warnings
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from scipy.stats import norm
warnings.filterwarnings("ignore")
B = r"D:\ARBODHAM_REBUILD"
PC, WORK, OUT = os.path.join(B, "results", "per_cancer"), os.path.join(B, "work"), os.path.join(B, "results", "validation")
SURV = glob.glob(os.path.join(B, "raw_data", "Survival_SupplementalTable_S1*")) + glob.glob(os.path.join(B, "external", "Survival_SupplementalTable_S1*"))
CUT, MIN_H, MIN_EVENTS = 2, 3, 10
MODULE = ["FAM83H", "FAM83H-AS1", "EXOSC4", "SHARPIN", "SLC52A2", "BOP1", "HGH1", "PYCRL", "TONSL", "RECQL4", "ARHGAP39"]
FOCUS = ["FAM83H-AS1", "FAM83H", "MODULE_8q24.3", "BUB1", "TPX2", "KIF11", "CDK1", "PLK1", "COL10A1", "CXCL9"]
def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.clip(q, 0, 1)
def stage_num(s):
    m = re.match(r"^\s*Stage\s+(IV|III|II|I)", str(s)); return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan
def cox(time, event, x, covars):
    df = pd.DataFrame({"t": time, "e": event, "x": x})
    for k, v in covars.items(): df[k] = v
    df = df.dropna()
    if df.e.sum() < MIN_EVENTS or df.x.std() == 0: return None
    try:
        r = PHReg(df.t.values, df.drop(columns=["t", "e"]).values, status=df.e.values, ties="efron").fit(disp=False)
        return float(r.params[0]), float(r.bse[0]), float(r.pvalues[0]), int(len(df)), int(df.e.sum())
    except Exception: return None
def meta(b, se):
    b, se = np.asarray(b), np.asarray(se); w = 1 / se ** 2; fe = (w * b).sum() / w.sum(); Q = (w * (b - fe) ** 2).sum(); k = len(b)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    wr = 1 / (se ** 2 + tau2); est = (wr * b).sum() / wr.sum(); sev = np.sqrt(1 / wr.sum())
    return est, sev, 2 * norm.sf(abs(est / sev)), tau2
if not SURV: raise SystemExit("Survival table not found in raw_data or external.")
sv = pd.read_csv(SURV[0], sep="\t"); sid = next(c for c in ("sample", "Sample") if c in sv.columns)
sv["sid"] = sv[sid].astype(str).str[:15]; sv = sv.drop_duplicates("sid").set_index("sid")
stage_col = next((c for c in ("ajcc_pathologic_tumor_stage", "clinical_stage") if c in sv.columns), None)
sv["stage_n"] = sv[stage_col].map(stage_num) if stage_col else np.nan
sv["age"] = pd.to_numeric(sv.get("age_at_initial_pathologic_diagnosis"), errors="coerce")
design = json.load(open(os.path.join(WORK, "design.json")))
genes = pd.read_csv(os.path.join(WORK, "gene_order.csv"))["gene_id"].values; gpos = pd.Series(np.arange(len(genes)), index=genes)
fr = []
for f in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
    d = pd.read_csv(f, usecols=["histotype", "gene_id", "symbol", "biotype", "TMS_norm", "scorable"])
    if d.scorable.sum() == 0: continue
    d = d[d.scorable == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
    d["pct"] = (np.arange(len(d)) + 1) / len(d) * 100; fr.append(d)
A = pd.concat(fr, ignore_index=True); top = A[A.pct <= CUT]
rec = top.groupby("gene_id").agg(symbol=("symbol", "first"), n=("histotype", "nunique")); hubs = rec[rec.n >= MIN_H]
sym2id = A.drop_duplicates("symbol").set_index("symbol")["gene_id"]; id2sym = A.drop_duplicates("gene_id").set_index("gene_id")["symbol"]
test_ids = list(dict.fromkeys(hubs.index.tolist() + [sym2id[s] for s in MODULE if s in sym2id.index]))
print(f"Testing {len(test_ids)} genes (+ 8q24.3 module score); survival file: {os.path.basename(SURV[0])}")
rows = []
for h in sorted(A.histotype.unique()):
    S = sv.reindex([t[:15] for t in design[h]["tumor"]]); X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
    use_stage = S.stage_n.notna().mean() >= 0.7
    for end in ("OS", "PFI"):
        if end not in S.columns: continue
        t, e = pd.to_numeric(S[f"{end}.time"], errors="coerce").values, pd.to_numeric(S[end], errors="coerce").values
        cov = {"age": S.age.values}
        if use_stage: cov["stage"] = S.stage_n.values
        mod = []
        for g in test_ids:
            if g not in gpos.index: continue
            x = np.asarray(X[gpos[g], :], float); z = (x - x.mean()) / (x.std() or 1)
            if id2sym.get(g) in MODULE: mod.append(z)
            r = cox(t, e, z, cov)
            if r: rows.append({"histotype": h, "endpoint": end, "gene_id": g, "symbol": id2sym.get(g), "logHR_perSD": r[0], "se": r[1],
                               "p": r[2], "n": r[3], "events": r[4], "stage_adjusted": use_stage})
        if len(mod) >= 3:
            ms = np.mean(mod, axis=0); ms = (ms - ms.mean()) / ms.std(); r = cox(t, e, ms, cov)
            if r: rows.append({"histotype": h, "endpoint": end, "gene_id": "MODULE_8q24.3", "symbol": "MODULE_8q24.3", "logHR_perSD": r[0],
                               "se": r[1], "p": r[2], "n": r[3], "events": r[4], "stage_adjusted": use_stage})
    print(f"  {h}: done (stage-adjusted: {use_stage})", flush=True)
R = pd.DataFrame(rows); R["fdr_within_histotype"] = R.groupby(["histotype", "endpoint"])["p"].transform(bh); R["HR_perSD"] = np.exp(R.logHR_perSD)
R.to_csv(os.path.join(OUT, "J_cox_per_histotype.csv"), index=False)
M = []
for (end, sym), g in R.groupby(["endpoint", "symbol"]):
    if len(g) < 3: continue
    est, se, p, tau2 = meta(g.logHR_perSD, g.se)
    M.append({"endpoint": end, "symbol": sym, "k_histotypes": len(g), "meta_HR_perSD": np.exp(est), "CI_low": np.exp(est - 1.96 * se),
              "CI_high": np.exp(est + 1.96 * se), "meta_p": p, "tau2": tau2,
              "n_sig_harmful_fdr05": int(((g.fdr_within_histotype < 0.05) & (g.logHR_perSD > 0)).sum())})
M = pd.DataFrame(M); M["meta_fdr"] = M.groupby("endpoint")["meta_p"].transform(bh); M = M.sort_values(["endpoint", "meta_p"])
M.to_csv(os.path.join(OUT, "J_cox_meta_analysis.csv"), index=False)
for end in ("OS", "PFI"):
    m = M[M.endpoint == end]
    if m.empty: continue
    print(f"\n=== {end}: {len(m)} genes | meta FDR < 0.05: {(m.meta_fdr < 0.05).sum()} (harmful {((m.meta_fdr < 0.05) & (m.meta_HR_perSD > 1)).sum()}, "
          f"protective {((m.meta_fdr < 0.05) & (m.meta_HR_perSD < 1)).sum()})")
    print(m.head(20)[["symbol", "k_histotypes", "meta_HR_perSD", "CI_low", "CI_high", "meta_p", "meta_fdr", "n_sig_harmful_fdr05"]].round(4).to_string(index=False))
    print("\nFocus genes:"); print(m[m.symbol.isin(FOCUS)][["symbol", "k_histotypes", "meta_HR_perSD", "CI_low", "CI_high", "meta_p", "meta_fdr"]].round(4).to_string(index=False))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for s in ("FAM83H-AS1", "MODULE_8q24.3"):
        g = R[(R.symbol == s) & (R.endpoint == "OS")].sort_values("histotype")
        if g.empty: continue
        fig, ax = plt.subplots(figsize=(5, 0.28 * len(g) + 1.2)); y = np.arange(len(g))[::-1]
        lo, hi = np.exp(g.logHR_perSD - 1.96 * g.se), np.exp(g.logHR_perSD + 1.96 * g.se)
        ax.errorbar(g.HR_perSD, y, xerr=[g.HR_perSD - lo, hi - g.HR_perSD], fmt="s", color="#2f6db5", ms=4, capsize=2, lw=1)
        ax.axvline(1, color="k", lw=0.7, ls="--"); ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels(g.histotype, fontsize=7)
        ax.set_xlabel("Hazard ratio per SD (OS), age/stage adjusted"); ax.set_title(s, fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"J_forest_{s}.png"), dpi=300); plt.close(fig)
    print("\nForest plots saved (J_forest_*.png)")
except Exception as ex: print("figure skipped:", ex)
print("Saved J_cox_per_histotype.csv and J_cox_meta_analysis.csv in", OUT)
