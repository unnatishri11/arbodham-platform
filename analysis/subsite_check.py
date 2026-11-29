"""ARBODHAM: sub-site-matched GTEx normals for colon and esophagus (section M).
GTEx 'Colon' includes sigmoid colon (mostly muscularis) and 'Esophagus' includes muscularis and
gastroesophageal junction, while TCGA tumors are epithelial. This rescores those histotypes against
TCGA normals + mucosal GTEx sub-sites only and compares with the original and TCGA-only rankings.
Needs work/tcga_normal_stats.npz from robustness.py (tcga check).
"""
import os, json, glob, gzip
import numpy as np, pandas as pd
from scipy import stats

B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
PC, WORK, OUT = os.path.join(B, "results", "per_cancer"), os.path.join(B, "work"), os.path.join(B, "results", "validation")
RAW = os.path.join(B, "raw_data")
TPM, PHENO = os.path.join(RAW, "TcgaTargetGtex_rsem_gene_tpm.gz"), os.path.join(RAW, "TcgaTargetGTEX_phenotype.txt.gz")
SUB = json.loads(os.environ.get("ARB_SUB", '{"Colon": ["Colon - Transverse"], "Esophagus": ["Esophagus - Mucosa"]}'))
SCORABLE = ("protein-coding", "lncRNA", "miRNA")
CUT, MIN_H, PSEUDO, EPS = 2, 3, 0.001, 1e-4
KEY = ["BUB1", "TPX2", "KIF11", "CDK1", "PLK1", "FAM83H", "FAM83H-AS1", "EXOSC4", "COL11A1", "CXCL10"]


def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); ok = np.isfinite(p); pv = p[ok]; n = len(pv)
    if n:
        o = np.argsort(pv); r = np.empty(n)
        r[o] = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]; q[ok] = np.clip(r, 0, 1)
    return q


def score(E, S, C, mask):
    out = np.full(len(E), np.nan)
    rk = lambda v: pd.Series(np.asarray(v, float)[mask]).rank(pct=True, method="average").values
    raw = (rk(E) + rk(S) + rk(C)) / 3
    out[mask] = (raw - raw.min()) / (raw.max() - raw.min() + EPS)
    return out


def top_set(ids, t):
    m = np.isfinite(t); k = int(np.floor(CUT * m.sum() / 100 + 1e-9))
    return set(np.asarray(ids)[m][np.argsort(-t[m], kind="stable")[:k]])


def hubs_of(sets):
    c = pd.Series([g for s in sets.values() for g in s]).value_counts()
    return set(c[c >= MIN_H].index)


def rescore(d, Xt, m2, v2, mt2, n2):
    n1 = Xt.shape[1]; m1, v1 = Xt.mean(1), Xt.var(1, ddof=1); se2 = v1 / n1 + v2 / n2
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (m1 - m2) / np.sqrt(se2); dfw = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        p = 2 * stats.t.sf(np.abs(t), dfw)
    p[~np.isfinite(p)] = 1.0
    E = np.log2((d.mean_tpm_tumor.values + PSEUDO) / (mt2 + PSEUDO)); fdr = bh(p); S = -np.log10(np.clip(fdr, 1e-300, 1))
    mask = d["mask"].values & np.isfinite(E)
    return E, S, fdr, p, score(E, S, d.betweenness.values, mask), mask


design = json.load(open(os.path.join(WORK, "design.json")))
genes = pd.read_csv(os.path.join(WORK, "gene_order.csv"))["gene_id"].values
gpos = pd.Series(np.arange(len(genes)), index=genes)
ann = pd.read_csv(os.path.join(WORK, "gene_annotation.csv"), index_col=0)
P = {}
for f in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
    d = pd.read_csv(f)
    if "scorable" in d and d.scorable.sum() > 0:
        d["mask"] = d.biotype.isin(SCORABLE) & np.isfinite(d.E) & np.isfinite(d.S)
        P[d.histotype.iloc[0]] = d
orig = {h: top_set(d.gene_id.values, d.TMS_norm.values) for h, d in P.items()}
orig_hubs = hubs_of(orig)

ph = pd.read_csv(PHENO, sep="\t", compression="gzip", encoding="latin-1", dtype=str)
ph.columns = [c.strip() for c in ph.columns]
gt = ph[ph["_study"].str.strip() == "GTEX"]
print("GTEx sub-sites available:")
for h in SUB:
    cats = gt[gt["sample"].isin(design[h]["normal_gtex"])]["detailed_category"].str.strip().value_counts()
    print(f"  {h}: " + ", ".join(f"{k} ({v})" for k, v in cats.items()))
sel = {h: gt[gt["sample"].isin(design[h]["normal_gtex"]) & gt["detailed_category"].str.strip().isin(c)]["sample"].tolist()
       for h, c in SUB.items()}
for h in SUB:
    print(f"  {h}: using {len(sel[h])} GTEx ({', '.join(SUB[h])}) + {len(design[h]['normal_tcga'])} TCGA normals")

need = sorted({s for h in SUB for s in sel[h] + design[h]["normal_tcga"]})
with gzip.open(TPM, "rt") as fh:
    gcol = fh.readline().split("\t")[0]
st = {f"{h}_{k}": np.full(len(genes), np.nan) for h in SUB for k in ("mtpm", "mlog", "vlog")}
row0 = 0
print("Reading normal columns from the TPM file...", flush=True)
for chunk in pd.read_csv(TPM, sep="\t", compression="gzip", usecols=[gcol] + need, index_col=0, chunksize=2000):
    v = chunk.values.astype(np.float64); tpm = np.clip(2.0 ** v - PSEUDO, 0, None); lg = np.log2(tpm + 1)
    cols = {s: i for i, s in enumerate(chunk.columns)}; r1 = row0 + len(chunk)
    for h in SUB:
        ci = [cols[s] for s in sel[h] + design[h]["normal_tcga"]]
        st[f"{h}_mtpm"][row0:r1] = tpm[:, ci].mean(1); st[f"{h}_mlog"][row0:r1] = lg[:, ci].mean(1)
        st[f"{h}_vlog"][row0:r1] = lg[:, ci].var(1, ddof=1)
    row0 = r1
cache = os.path.join(WORK, "tcga_normal_stats.npz")
tc = dict(np.load(cache, allow_pickle=True)) if os.path.exists(cache) else {}

rows, sub_sets, tc_sets = [], dict(orig), dict(orig)
os.makedirs(os.path.join(B, "results", "per_cancer_subsite"), exist_ok=True)
for h in SUB:
    d = P[h]; idx = gpos.reindex(d.gene_id).values.astype(int)
    X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
    o = np.argsort(idx); Xt = np.empty((len(idx), X.shape[1])); Xt[o] = np.asarray(X[idx[o], :], dtype=np.float64)
    n2 = len(sel[h]) + len(design[h]["normal_tcga"])
    E, S, fdr, p, t_sub, m = rescore(d, Xt, st[f"{h}_mlog"][idx], st[f"{h}_vlog"][idx], st[f"{h}_mtpm"][idx], n2)
    sub_sets[h] = top_set(d.gene_id.values, t_sub)
    r = {"histotype": h, "n_gtex_subsite": len(sel[h]), "n_tcga": len(design[h]["normal_tcga"]),
         "E_rho_vs_original": stats.spearmanr(d.E.values[m], E[m]).correlation,
         "top2_shared_with_original_pct": 100 * len(sub_sets[h] & orig[h]) / len(orig[h]),
         "median_log2FC": float(np.nanmedian(Xt.mean(1) - st[f"{h}_mlog"][idx]))}
    if f"{h}_mlog" in tc:
        Et, _, _, _, t_tc, _ = rescore(d, Xt, tc[f"{h}_mlog"][idx], tc[f"{h}_vlog"][idx], tc[f"{h}_mtpm"][idx],
                                       len(design[h]["normal_tcga"]))
        tc_sets[h] = top_set(d.gene_id.values, t_tc)
        mm = m & np.isfinite(Et)
        r.update({"E_rho_vs_tcga_only": stats.spearmanr(E[mm], Et[mm]).correlation,
                  "top2_shared_with_tcga_only_pct": 100 * len(sub_sets[h] & tc_sets[h]) / len(tc_sets[h]),
                  "original_vs_tcga_only_top2_pct": 100 * len(orig[h] & tc_sets[h]) / len(orig[h])})
    rows.append(r)
    out = d.drop(columns=["mask"]).copy()
    out["E"], out["p"], out["FDR"], out["S"], out["TMS_norm"] = E, p, fdr, S, t_sub
    out.sort_values("TMS_norm", ascending=False).to_csv(os.path.join(B, "results", "per_cancer_subsite", f"{h}_TMS.csv"), index=False)

M = pd.DataFrame(rows); M.to_csv(os.path.join(OUT, "M_subsite_normals.csv"), index=False)
print("\nM. SUB-SITE-MATCHED NORMALS")
print(M.round(3).T.to_string())
sh = hubs_of(sub_sets); kept = orig_hubs & sh
print(f"\nHubs with sub-site normals for {', '.join(SUB)}: {len(sh)} | shared with original {len(kept)} "
      f"({100 * len(kept) / max(len(orig_hubs), 1):.1f}%)")
kid = {s: ann.index[ann.symbol == s].tolist() for s in KEY}
print("Key genes still hubs: " + ", ".join(f"{s} {'yes' if any(i in sh for i in ids) else 'no'}" for s, ids in kid.items()))
print(f"Rescored tables saved in results\\per_cancer_subsite (not used by other scripts unless you choose to adopt them).")
