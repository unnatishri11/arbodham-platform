import os, re, json, glob, warnings
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from scipy.stats import norm, fisher_exact, mannwhitneyu
warnings.filterwarnings("ignore")
B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
PC, WORK, OUT = os.path.join(B, "results", "per_cancer"), os.path.join(B, "work"), os.path.join(B, "results", "validation")
SURV = glob.glob(os.path.join(B, "raw_data", "Survival_SupplementalTable_S1*")) + glob.glob(os.path.join(B, "external", "Survival_SupplementalTable_S1*"))
CUT, MIN_H, MIN_EVENTS, SEED, NBINS = 2, 3, 10, 7, 20
rng = np.random.default_rng(SEED)

def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); ok = np.isfinite(p); pv = p[ok]; n = len(pv)
    if n:
        o = np.argsort(pv); r = np.empty(n); r[o] = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]; q[ok] = np.clip(r, 0, 1)
    return q

def stage_num(s):
    m = re.match(r"^\s*Stage\s+(IV|III|II|I)", str(s)); return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan

def cox(time, event, x, covars):
    df = pd.DataFrame({"t": time, "e": event, "x": x})
    for k, v in covars.items(): df[k] = v
    df = df.dropna()
    if df.e.sum() < MIN_EVENTS or df.x.std() == 0: return None
    try:
        r = PHReg(df.t.values, df.drop(columns=["t", "e"]).values, status=df.e.values, ties="efron").fit(disp=False)
        return float(r.params[0]), float(r.bse[0])
    except Exception: return None

def meta_table(R):
    R = R[np.isfinite(R.b) & np.isfinite(R.se) & (R.se > 0) & (R.se < 10)]
    rows = []
    for (end, g_), g in R.groupby(["endpoint", "gene_id"]):
        if len(g) < 3: continue
        b, se = g.b.values, g.se.values; w = 1 / se ** 2; fe = (w * b).sum() / w.sum(); Q = (w * (b - fe) ** 2).sum(); k = len(b)
        tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (se ** 2 + tau2)
        est = (wr * b).sum() / wr.sum(); sev = np.sqrt(1 / wr.sum())
        rows.append({"endpoint": end, "gene_id": g_, "k": k, "logHR": est, "p": 2 * norm.sf(abs(est / sev))})
    M = pd.DataFrame(rows, columns=["endpoint", "gene_id", "k", "logHR", "p"])
    M["fdr"] = M.groupby("endpoint")["p"].transform(bh) if len(M) else []
    return M

# ---------------- gene sets
fr = []
for f in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
    d = pd.read_csv(f, usecols=["histotype", "gene_id", "symbol", "TMS_norm", "scorable", "mean_tpm_tumor"])
    if d.scorable.sum() == 0: continue
    d = d[d.scorable == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
    d["pct"] = (np.arange(len(d)) + 1) / len(d) * 100; fr.append(d)
A = pd.concat(fr, ignore_index=True)
rec = A[A.pct <= CUT].groupby("gene_id").histotype.nunique()
hubs = set(rec[rec >= MIN_H].index)
expr = A.groupby("gene_id").mean_tpm_tumor.apply(lambda x: np.log2(x + 1).mean())
nh = A.groupby("gene_id").histotype.nunique()
pool = expr[(~expr.index.isin(hubs)) & (nh.reindex(expr.index) >= MIN_H)]
hub_expr = expr.reindex(list(hubs)).dropna()
edges = np.quantile(pd.concat([hub_expr, pool]), np.linspace(0, 1, NBINS + 1)); edges[-1] += 1e-9
NH_BINS = [0, 8, 11, 13, 15, 16, 99]                 # strata of the number of histotypes in which a gene was scored
def stratum(ids, vals):
    eb = np.digitize(vals, edges[1:-1]); hb_ = np.digitize(nh.reindex(ids).values, NH_BINS)
    return pd.Series([f"{a}_{b}" for a, b in zip(eb, hb_)], index=ids)
hs, ps_ = stratum(hub_expr.index, hub_expr.values), stratum(pool.index, pool.values)
ctrl, short = [], 0
for st, n_ in hs.value_counts().items():
    cand = ps_[ps_ == st].index.values
    take = min(n_, len(cand)); short += n_ - take
    ctrl += list(rng.choice(cand, size=take, replace=False))
print(f"Matched on expression bin x number of scored histotypes; strata short of candidates: {short} genes")
print(f"Scored histotypes, median (IQR): hubs {nh.reindex(list(hubs)).median():.0f} "
      f"({nh.reindex(list(hubs)).quantile(.25):.0f}-{nh.reindex(list(hubs)).quantile(.75):.0f}) | "
      f"controls {nh.reindex(ctrl).median():.0f} ({nh.reindex(ctrl).quantile(.25):.0f}-{nh.reindex(ctrl).quantile(.75):.0f})")
print(f"Hubs: {len(hubs)} | expression-matched random non-hub genes: {len(ctrl)} "
      f"(median log2 TPM hubs {hub_expr.median():.2f} vs control {expr.reindex(ctrl).median():.2f})")

# ---------------- Cox for control genes
sv = pd.read_csv(SURV[0], sep="\t"); sid = next(c for c in ("sample", "Sample") if c in sv.columns)
sv["sid"] = sv[sid].astype(str).str[:15]; sv = sv.drop_duplicates("sid").set_index("sid")
stage_col = next((c for c in ("ajcc_pathologic_tumor_stage", "clinical_stage") if c in sv.columns), None)
sv["stage_n"] = sv[stage_col].map(stage_num) if stage_col else np.nan
sv["age"] = pd.to_numeric(sv.get("age_at_initial_pathologic_diagnosis"), errors="coerce")
design = json.load(open(os.path.join(WORK, "design.json")))
genes = pd.read_csv(os.path.join(WORK, "gene_order.csv"))["gene_id"].values; gpos = pd.Series(np.arange(len(genes)), index=genes)
rows = []
for h in sorted(A.histotype.unique()):
    S = sv.reindex([t[:15] for t in design[h]["tumor"]]); X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
    use_stage = S.stage_n.notna().mean() >= 0.7
    for end in ("OS", "PFI"):
        if end not in S.columns: continue
        t, e = pd.to_numeric(S[f"{end}.time"], errors="coerce").values, pd.to_numeric(S[end], errors="coerce").values
        cov = {"age": S.age.values}
        if use_stage: cov["stage"] = S.stage_n.values
        for g in ctrl:
            x = np.asarray(X[gpos[g], :], float); z = (x - x.mean()) / (x.std() or 1)
            r = cox(t, e, z, cov)
            if r: rows.append({"histotype": h, "endpoint": end, "gene_id": g, "b": r[0], "se": r[1]})
    print(f"  {h}: control genes done", flush=True)
Mc = meta_table(pd.DataFrame(rows)); Mc["set"] = "random matched"
Rh = pd.read_csv(os.path.join(OUT, "J_cox_per_histotype.csv")).rename(columns={"logHR_perSD": "b"})
Mh = meta_table(Rh[Rh.gene_id.isin(hubs)]); Mh["set"] = "hubs"
prolif = None
pf = os.path.join(OUT, f"B_hubs_top{CUT}pct_proliferation.csv")
if os.path.exists(pf):
    pl = pd.read_csv(pf, index_col=0)
    nonp = set(pl[pl.proliferation_linked == 0].index)
    Mn = meta_table(Rh[Rh.gene_id.isin(nonp)]); Mn["set"] = "non-proliferation hubs"; prolif = Mn
ALL = pd.concat([m for m in [Mh, Mc, prolif] if m is not None and len(m)], ignore_index=True)
ALL[["logHR", "p", "fdr"]] = ALL[["logHR", "p", "fdr"]].astype(float)
ALL = ALL.rename(columns={"fdr": "fdr_within_set"})
J = pd.concat([Mh, Mc], ignore_index=True)
J["fdr_joint"] = J.groupby("endpoint")["p"].transform(bh)
ALL = ALL.merge(J[["endpoint", "gene_id", "fdr_joint"]].drop_duplicates(["endpoint", "gene_id"]), on=["endpoint", "gene_id"], how="left")
ALL["fdr"] = ALL["fdr_joint"]
print("\nGenes eligible for meta-analysis (tested in >= 3 histotypes) and histotypes per gene, median:")
for (end, st), g in ALL.groupby(["endpoint", "set"]):
    print(f"  {end:4s} {st:24s} n = {len(g):4d} | histotypes per gene {g.k.median():.0f}")
ALL.to_csv(os.path.join(OUT, "K_survival_vs_random_control_v2.csv"), index=False)
print("\nK. PROGNOSTIC RATE: hubs vs random genes matched on expression and number of histotypes (BH across hubs + controls jointly)")
for end in ("OS", "PFI"):
    tab = []
    for s, g in ALL[ALL.endpoint == end].groupby("set"):
        tab.append({"set": s, "genes": len(g), "FDR<0.05 (%)": (g.fdr < 0.05).mean() * 100,
                    "adverse FDR<0.05 (%)": ((g.fdr < 0.05) & (g.logHR > 0)).mean() * 100,
                    "median |log HR|": g.logHR.abs().median()})
    T = pd.DataFrame(tab); print(f"\n{end}:"); print(T.round(3).to_string(index=False))
    h_, c_ = ALL[(ALL.endpoint == end) & (ALL.set == "hubs")], ALL[(ALL.endpoint == end) & (ALL.set == "random matched")]
    o, p = fisher_exact([[int((h_.fdr < 0.05).sum()), int((h_.fdr >= 0.05).sum())], [int((c_.fdr < 0.05).sum()), int((c_.fdr >= 0.05).sum())]])
    u = mannwhitneyu(h_.logHR.abs(), c_.logHR.abs(), alternative="greater").pvalue
    print(f"  hubs vs random: odds ratio {o:.2f}, Fisher P = {p:.2e}; effect size (|log HR|) Mann-Whitney P = {u:.2e}")
    n_ = ALL[(ALL.endpoint == end) & (ALL.set == "non-proliferation hubs")]
    if len(n_):
        o2, p2 = fisher_exact([[int((n_.fdr < 0.05).sum()), int((n_.fdr >= 0.05).sum())], [int((c_.fdr < 0.05).sum()), int((c_.fdr >= 0.05).sum())]])
        print(f"  non-proliferation hubs vs random: {100 * (n_.fdr < 0.05).mean():.1f}% vs {100 * (c_.fdr < 0.05).mean():.1f}%, odds ratio {o2:.2f}, Fisher P = {p2:.2e}")
print("\nSaved K_survival_vs_random_control_v2.csv")
