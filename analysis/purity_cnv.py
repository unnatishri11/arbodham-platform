"""ARBODHAM: tumor purity + 8q24 copy-number analysis of multi-cancer hubs."""
import os, re, gzip, json, glob
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr, binomtest

B = r"D:\ARBODHAM_REBUILD"
PC, WORK, EXT = os.path.join(B, "results", "per_cancer"), os.path.join(B, "work"), os.path.join(B, "external")
OUT = os.path.join(B, "results", "validation")
GTF = os.path.join(B, "raw_data", "gencode.v23.annotation.gtf.gz")
CUT, MIN_H, R_PURITY, BLOCK = 2, 3, 0.5, 2000
REPORT = []

def say(s=""):
    print(s, flush=True); REPORT.append(str(s))

def srank(M):
    R = rankdata(M, axis=1).astype(np.float64); R -= R.mean(1, keepdims=True)
    n = np.sqrt((R ** 2).sum(1, keepdims=True)); n[n == 0] = 1
    return R / n

def resid(Y, x):
    xc = x - x.mean(); beta = (Y - Y.mean(1, keepdims=True)) @ xc / (xc @ xc)
    return Y - np.outer(beta, xc)

os.makedirs(OUT, exist_ok=True)
design = json.load(open(os.path.join(WORK, "design.json")))
genes = pd.read_csv(os.path.join(WORK, "gene_order.csv"))["gene_id"].values
gpos = pd.Series(np.arange(len(genes)), index=genes)
fr = []
for f in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
    d = pd.read_csv(f)
    if "scorable" not in d or d["scorable"].sum() == 0: continue
    d = d[d.scorable == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
    d["pct"] = (np.arange(len(d)) + 1) / len(d) * 100; fr.append(d)
A = pd.concat(fr, ignore_index=True)
top = A[A.pct <= CUT]
rec = top.groupby("gene_id").agg(symbol=("symbol", "first"), biotype=("biotype", "first"), n_histotypes=("histotype", "nunique"))
hubs = rec[rec.n_histotypes >= MIN_H].copy()
say(f"Top {CUT}% | multi-cancer hubs (>= {MIN_H} histotypes): {len(hubs)}")

# F. purity
pf = glob.glob(os.path.join(EXT, "TCGA_mastercalls*.txt")); F_rows = []
if pf:
    pur = pd.read_csv(pf[0], sep="\t"); idcol = next(c for c in ("array", "sample") if c in pur.columns)
    pur = pur[pur["purity"].notna()]; pur["sid"] = pur[idcol].astype(str).str[:15]
    purity = pur.drop_duplicates("sid").set_index("sid")["purity"].astype(float)
    say(f"\nF. TUMOR PURITY (ABSOLUTE): {len(purity):,} tumors with purity estimates")
    for h in sorted(top.histotype.unique()):
        tum = design[h]["tumor"]; x = purity.reindex([t[:15] for t in tum]); ok = x.notna().values
        if ok.sum() < 20:
            say(f"  {h}: only {ok.sum()} tumors with purity -> skipped"); continue
        X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
        sc = A[A.histotype == h]; idx = gpos.reindex(sc.gene_id).values.astype(int)
        Y = np.asarray(X[idx][:, ok], dtype=np.float64); xv = x.values[ok]
        keep = Y.std(1) > 0; Y, sc_ids = Y[keep], sc.gene_id.values[keep]
        xr = rankdata(xv).astype(float); xr = (xr - xr.mean()) / np.sqrt(((xr - xr.mean()) ** 2).sum())
        r_pur = srank(Y) @ xr
        tsel = np.isin(sc_ids, top[top.histotype == h].gene_id.values)
        Zb, Za = srank(Y), srank(resid(Y, xv))
        deg_b, deg_a = np.zeros(tsel.sum()), np.zeros(tsel.sum()); T_b, T_a = Zb[tsel], Za[tsel]
        for s in range(0, len(Y), BLOCK):
            deg_b += (np.abs(T_b @ Zb[s:s + BLOCK].T) >= 0.7).sum(1)
            deg_a += (np.abs(T_a @ Za[s:s + BLOCK].T) >= 0.7).sum(1)
        deg_b -= 1; deg_a -= 1
        F_rows.append(pd.DataFrame({"histotype": h, "gene_id": sc_ids[tsel], "purity_r": r_pur[tsel],
                                    "degree_before": deg_b, "degree_after": deg_a,
                                    "degree_retained": np.where(deg_b > 0, deg_a / np.maximum(deg_b, 1), np.nan)}))
        say(f"  {h}: {ok.sum()} tumors | median |r| with purity (top genes) {np.median(np.abs(r_pur[tsel])):.2f} "
            f"| median degree retained after adjustment {np.nanmedian(F_rows[-1].degree_retained):.2f}")
    if F_rows:
        F = pd.concat(F_rows, ignore_index=True); F.to_csv(os.path.join(OUT, "F_purity_top_genes.csv"), index=False)
        hubs = hubs.join(F.groupby("gene_id").agg(median_purity_r=("purity_r", "median"),
                                                  median_degree_retained=("degree_retained", "median")))
        hubs["program_purity"] = np.where(hubs.median_purity_r <= -R_PURITY, "microenvironment (purity-linked)",
                                 np.where(hubs.median_purity_r >= R_PURITY, "tumor-cell (purity-linked)", "purity-independent"))
        say("\nHubs by purity class: " + str(hubs.program_purity.value_counts().to_dict()))
        say("Microenvironment hubs (expression falls with purity), top 25: " +
            ", ".join(hubs[hubs.program_purity.str.startswith("micro")].sort_values("n_histotypes", ascending=False).symbol.head(25)))
        say(f"Hubs keeping >= 50% of their network degree after purity adjustment: "
            f"{int((hubs.median_degree_retained >= 0.5).sum())} of {int(hubs.median_degree_retained.notna().sum())}")
else:
    say("\nF. Purity file not found in external -> skipped")

# G. genomic position + 8q24 copy number
say("\nG. GENOMIC POSITION AND COPY NUMBER"); loc = {}
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if line.startswith("#"): continue
        p = line.split("\t", 8)
        if len(p) > 8 and p[2] == "gene":
            loc[re.search(r'gene_id "([^"]+)"', p[8]).group(1)] = (p[0], int(p[3]))
hubs["chrom"] = [loc.get(g, ("NA", 0))[0] for g in hubs.index]
hubs["start_mb"] = [loc.get(g, ("NA", 0))[1] / 1e6 for g in hubs.index]
in8q24 = (hubs.chrom == "chr8") & (hubs.start_mb >= 116.7)
uni = [loc.get(g, ("NA", 0)) for g in A.gene_id.unique()]
p_bg = np.mean([(c == "chr8") and (s / 1e6 >= 116.7) for c, s in uni])
bt = binomtest(int(in8q24.sum()), len(hubs), p_bg, alternative="greater")
say(f"Hubs on 8q24 (chr8 >= 116.7 Mb): {int(in8q24.sum())} of {len(hubs)} (expected {p_bg * len(hubs):.1f}; binomial P = {bt.pvalue:.2e})")
say("  8q24 hubs: " + ", ".join(f"{s} ({m:.1f} Mb)" for s, m in zip(hubs[in8q24].symbol, hubs[in8q24].start_mb)))
say("Hubs per chromosome (top 8): " + ", ".join(f"{k} {v}" for k, v in hubs.chrom.value_counts().head(8).items()))
cf = glob.glob(os.path.join(EXT, "Gistic2*by_genes*")); G_rows = []
if cf:
    cn = pd.read_csv(cf[0], sep="\t", index_col=0, compression="gzip" if cf[0].endswith(".gz") else None)
    cn.columns = [c[:15] for c in cn.columns]; sym_of = hubs.symbol.to_dict()
    targets = list(dict.fromkeys(hubs[in8q24].index.tolist() + [g for g, s in sym_of.items() if s in ("FAM83H-AS1", "FAM83H", "MYC")]))
    for h in sorted(top.histotype.unique()):
        tum = [t[:15] for t in design[h]["tumor"]]; common = [t for t in tum if t in cn.columns]
        if len(common) < 20: continue
        X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r"); col = [tum.index(t) for t in common]
        for g in targets:
            s = sym_of.get(g)
            if s not in cn.index or g not in gpos.index: continue
            c = cn.loc[s, common].astype(float).values; e = np.asarray(X[gpos[g], col], dtype=float)
            if np.std(c) == 0 or np.std(e) == 0: continue
            G_rows.append({"histotype": h, "symbol": s, "pct_tumors_gain": (c >= 1).mean() * 100,
                           "pct_tumors_amp": (c >= 2).mean() * 100, "spearman_expr_vs_cn": spearmanr(c, e).correlation, "n": len(common)})
    if G_rows:
        G = pd.DataFrame(G_rows); G.to_csv(os.path.join(OUT, "G_8q24_copy_number.csv"), index=False)
        say("\nCopy number vs expression for 8q24 hubs and FAM83H / FAM83H-AS1 (median across histotypes):")
        say(G.groupby("symbol")[["pct_tumors_gain", "pct_tumors_amp", "spearman_expr_vs_cn"]].median().round(2)
            .sort_values("spearman_expr_vs_cn", ascending=False).to_string())
    else:
        say("No copy-number matches for the 8q24 genes (check gene symbols in the GISTIC file).")
else:
    say("GISTIC file not found in external -> copy-number part skipped")
hubs.to_csv(os.path.join(OUT, f"F_G_hubs_top{CUT}pct_annotated.csv"))
open(os.path.join(OUT, "F_G_REPORT.txt"), "w", encoding="utf-8").write("\n".join(REPORT))
say(f"\nSaved in {OUT}")
