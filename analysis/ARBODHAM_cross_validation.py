"""
ARBODHAM - leave-one-cancer-out cross-validation of the TMS weights, and efficacy-versus-toxicity comparison.

Produces the analyses in Fig. 3A and Fig. 4B and Supplementary Table S4b-c (results/validation/
H_weights_leave_one_cancer_out.csv and I_efficacy_vs_toxicity.csv).

What it does
  1. Loads the per-histotype rankings (results/per_cancer/*_TMS.csv) and DepMap 24Q4 CRISPR gene effects
     (external/CRISPRGeneEffect.csv, external/Model.csv).
  2. Defines the reference for each histotype: genes with mean Chronos gene effect < -0.5 across cell lines of the
     matched lineage; pan-essential genes are those with effect < -0.5 in >= 90% of all cell lines.
  3. Builds every weight vector (w_E, w_S, w_C) on a 0.1 grid with w_E + w_S + w_C = 1 (66 combinations).
  4. Leave-one-cancer-out: for each held-out histotype, picks the weights with the highest mean AUPRC on the other
     histotypes, then scores the held-out histotype with those weights. Equal weights (1/3 each), betweenness only,
     degree only and expression change only are scored on the same held-out histotype for comparison.
  5. For each ranking, reports the composition of its top 2%: lineage dependencies, selective dependencies
     (dependency but not pan-essential), pan-essential genes (toxicity risk) and tumor-upregulated genes (E > 1).

Run:  python ARBODHAM_cross_validation.py        (set ARB_BASE to the project folder if it is not D:\\ARBODHAM_REBUILD)
Requires: numpy, pandas, scikit-learn.
"""
import os, glob, itertools, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD"); EXT = os.path.join(B, "external"); OUT = os.path.join(B, "results", "validation")
CUT = 2
fr = []
for f in sorted(glob.glob(os.path.join(B, "results", "per_cancer", "*_TMS.csv"))):
    d = pd.read_csv(f, usecols=lambda c: c in ("histotype","gene_id","symbol","biotype","E","S","betweenness","degree","pagerank","E_r","S_r","C_r","TMS_norm","scorable"))
    if "scorable" not in d or d.scorable.sum() == 0: continue
    fr.append(d[d.scorable == 1].copy())
A = pd.concat(fr, ignore_index=True)
E = pd.read_csv(glob.glob(os.path.join(EXT, "CRISPRGeneEffect*.csv"))[0], index_col=0); E.columns = [c.split(" (")[0] for c in E.columns]
M = pd.read_csv(glob.glob(os.path.join(EXT, "Model*.csv"))[0], dtype=str); M = M.set_index("ModelID" if "ModelID" in M else "DepMap_ID")
lin = M["OncotreeLineage"].reindex(E.index).fillna("").str.lower()
KW = {"Bile_duct":["biliary"],"Bladder":["bladder"],"Brain":["cns","brain"],"Breast":["breast"],"Cervix":["cervix"],"Colon":["bowel"],
      "Endometrium":["uterus"],"Esophagus":["esophagus"],"Head_and_Neck_region":["head and neck"],"Kidney":["kidney"],"Liver":["liver"],
      "Lung":["lung"],"Ovary":["ovary"],"Pancreas":["pancreas"],"Paraganglia":["peripheral nervous"],"Prostate":["prostate"]}
dep = {}
for h, k in KW.items():
    s = lin.apply(lambda x: any(w in x for w in k))
    if s.sum() >= 3:
        md = E.loc[s.values].mean(); dep[h] = set(md[md < -0.5].index)
pan = set(E.columns[((E < -0.5).mean(axis=0) >= 0.9).values])          # essential in >= 90% of all cell lines
print(f"Histotypes with DepMap lineage: {len(dep)} | pan-essential (common essential) genes: {len(pan)}")
A = A[A.histotype.isin(dep)].copy()
A["y"] = [s in dep[h] for s, h in zip(A.symbol, A.histotype)]
A["pan"] = A.symbol.isin(pan)
for c in ("degree", "pagerank", "E", "S", "betweenness"):
    A[c + "_r"] = A.groupby("histotype")[c].rank(pct=True)

def scores(df, w):
    return w[0] * df.E_r + w[1] * df.S_r + w[2] * df.C_r

grid = [w for w in itertools.product(np.round(np.arange(0, 1.01, 0.1), 1), repeat=2) if w[0] + w[1] <= 1.0001]
grid = [(float(a), float(b), float(round(1 - a - b, 1))) for a, b in grid]
H = sorted(A.histotype.unique())
ap = {}
for w in grid:
    for h in H:
        d = A[A.histotype == h]; ap[(w, h)] = average_precision_score(d.y, scores(d, w))
rows = []
for h in H:
    train = [x for x in H if x != h]
    best = max(grid, key=lambda w: np.mean([ap[(w, t)] for t in train]))
    d = A[A.histotype == h]
    rows.append({"held_out": h, "best_weights_E_S_C": best, "AUPRC_cv_weights": ap[(best, h)],
                 "AUPRC_equal_weights": average_precision_score(d.y, (d.E_r + d.S_r + d.C_r) / 3),
                 "AUPRC_C_only": average_precision_score(d.y, d.C_r), "AUPRC_degree_only": average_precision_score(d.y, d.degree_r),
                 "AUPRC_E_only": average_precision_score(d.y, d.E_r), "baseline": d.y.mean()})
cv = pd.DataFrame(rows)
cv.to_csv(os.path.join(OUT, "H_weights_leave_one_cancer_out.csv"), index=False)
print("\nH. LEAVE-ONE-CANCER-OUT WEIGHT SELECTION (objective: DepMap AUPRC)")
print(cv.round(3).to_string(index=False))
print("\nMean held-out AUPRC: CV-chosen weights {:.3f} | equal weights {:.3f} | C only {:.3f} | degree only {:.3f} | E only {:.3f} | baseline {:.3f}".format(
    cv.AUPRC_cv_weights.mean(), cv.AUPRC_equal_weights.mean(), cv.AUPRC_C_only.mean(), cv.AUPRC_degree_only.mean(), cv.AUPRC_E_only.mean(), cv.baseline.mean()))
allbest = max(grid, key=lambda w: np.mean([ap[(w, t)] for t in H]))
print("Most often chosen weights (E, S, C):", cv.best_weights_E_S_C.value_counts().head(3).to_dict(), "| best on all cancers:", allbest)

print(f"\nI. EFFICACY vs TOXICITY in the top {CUT}% of each ranking (lineage-matched DepMap)")
rankers = {"TMS equal weights": (A.E_r + A.S_r + A.C_r) / 3, f"TMS CV weights {allbest}": scores(A, allbest),
           "Degree only": A.degree_r, "Betweenness only": A.C_r, "PageRank only": A.pagerank_r, "Expression only (E)": A.E_r}
rows = []
for name, sc in rankers.items():
    A["_s"] = sc
    A["_pct"] = A.groupby("histotype")["_s"].rank(ascending=False, pct=True, method="first") * 100
    t = A[A._pct <= CUT]
    sel = t.y & ~t.pan
    rows.append({"ranking": name, "pct_lineage_dependency": t.y.mean() * 100, "pct_pan_essential (toxicity risk)": t.pan.mean() * 100,
                 "pct_selective_dependency (dependency, not pan-essential)": sel.mean() * 100,
                 "pct_upregulated_in_tumor (E>1)": (t.E > 1).mean() * 100})
I = pd.DataFrame(rows); I.to_csv(os.path.join(OUT, "I_efficacy_vs_toxicity.csv"), index=False)
print(I.round(1).to_string(index=False))
