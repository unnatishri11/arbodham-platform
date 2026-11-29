"""ARBODHAM: independent validation of the new hubs in GEO microarray cohorts (section N)."""
import os, re, gzip, glob, urllib.request
import numpy as np, pandas as pd
from scipy import stats

B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
PC, OUT = os.path.join(B, "results", "per_cancer"), os.path.join(B, "results", "validation")
GEO = os.path.join(B, "external", "geo")
DATASETS = {"GSE42568": ("GPL570", "Breast", (17, 104)),
            "GSE15852": ("GPL96", "Breast", (43, 43)),
            "GSE31210": ("GPL570", "Lung", (20, 226))}
CUT, MIN_H = 2, 3
KEY = ["BUB1", "TPX2", "KIF11", "CDK1", "PLK1", "TOP2A", "FAM83H", "FAM83H-AS1", "EXOSC4", "BOP1", "RECQL4",
       "COL10A1", "COL11A1", "MMP11", "CTHRC1", "CXCL9", "CXCL10", "TAP1", "STAT1"]
REPORT = []


def say(s=""):
    print(s, flush=True); REPORT.append(str(s))


def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); ok = np.isfinite(p); pv = p[ok]; n = len(pv)
    if n:
        o = np.argsort(pv); r = np.empty(n)
        r[o] = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]; q[ok] = np.clip(r, 0, 1)
    return q


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return True
    try:
        say(f"  downloading {url}")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as ex:
        say(f"  download failed ({ex}). Put the file in {GEO} by hand and rerun.")
        return False


def nnn(acc):
    return acc[:-3] + "nnn" if len(acc) > 6 else acc[:3] + "nnn"


def read_matrix(path):
    meta, rows, in_tab = {}, [], False
    with gzip.open(path, "rt", encoding="latin-1") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_tab = True; continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_tab:
                rows.append(line.split("\t"))
            elif line.startswith("!Sample_"):
                f = line.split("\t"); k = f[0]
                vals = [v.strip('"') for v in f[1:]]
                meta.setdefault(k, []).append(vals)
    hdr = [h.strip('"') for h in rows[0]]
    df = pd.DataFrame([r[1:] for r in rows[1:]], index=[r[0].strip('"') for r in rows[1:]], columns=hdr[1:])
    return df.apply(pd.to_numeric, errors="coerce"), meta


def classify(meta, expected):
    best = None
    for k, rowlist in meta.items():
        for vals in rowlist:
            lab = []
            for v in vals:
                s = v.lower()
                non = re.search(r"non-?tumou?r|non-?cancer|non-?malignan", s)
                n = bool(re.search(r"\bnormal\b|adjacent", s) or non)
                t = bool(re.search(r"tumou?r|cancer|carcinoma|malignan", s)) and not non
                lab.append("N" if n and not t else "T" if t and not n else "?")
            if "?" in lab or "N" not in lab or "T" not in lab:
                continue
            nn, nt = lab.count("N"), lab.count("T")
            err = abs(nn - expected[0]) + abs(nt - expected[1])
            if best is None or err < best[0]:
                best = (err, k, lab)
    return best


def read_annot(path):
    rows, on = [], False
    with gzip.open(path, "rt", encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("!platform_table_begin"):
                on = True; continue
            if line.startswith("!platform_table_end"):
                break
            if on:
                rows.append(line.rstrip("\n").split("\t"))
    a = pd.DataFrame(rows[1:], columns=rows[0])
    sc = next(c for c in a.columns if c.lower() in ("gene symbol", "gene_symbol", "symbol"))
    return a.set_index("ID")[sc]


def ranking(h):
    d = pd.read_csv(os.path.join(PC, f"{h}_TMS.csv"))
    d = d[d.scorable == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
    d["pct"] = (np.arange(len(d)) + 1) / len(d) * 100
    return d


os.makedirs(OUT, exist_ok=True); os.makedirs(GEO, exist_ok=True)
fr = [ranking(os.path.basename(f)[:-8]) for f in sorted(glob.glob(os.path.join(PC, "*_TMS.csv")))]
fr = [d for d in fr if len(d)]
A = pd.concat(fr, ignore_index=True)
rec = A[A.pct <= CUT].groupby("symbol").histotype.nunique()
hubs = set(rec[rec >= MIN_H].index)
say(f"Multi-cancer hubs (top {CUT}% in >= {MIN_H} histotypes): {len(hubs)}")

res, keyrows = [], []
for gse, (gpl, h, expected) in DATASETS.items():
    say("\n" + "=" * 70 + f"\n{gse} ({gpl}) vs TCGA {h}\n" + "=" * 70)
    mf, af = os.path.join(GEO, f"{gse}_series_matrix.txt.gz"), os.path.join(GEO, f"{gpl}.annot.gz")
    ok = fetch(f"https://ftp.ncbi.nlm.nih.gov/geo/series/{nnn(gse)}/{gse}/matrix/{gse}_series_matrix.txt.gz", mf)
    ok &= fetch(f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{nnn(gpl)}/{gpl}/annot/{gpl}.annot.gz", af)
    if not ok:
        continue
    X, meta = read_matrix(mf)
    cl = classify(meta, expected)
    if cl is None:
        say("  Could not find a field that separates normal and tumor samples. Metadata fields:")
        for k, v in meta.items():
            say(f"    {k}: {sorted(set(v[0]))[:6]}")
        continue
    err, field, lab = cl
    lab = np.array(lab)
    say(f"  Labels from {field}: {int((lab == 'N').sum())} normal, {int((lab == 'T').sum())} tumor "
        f"(expected {expected[0]} / {expected[1]})" + ("" if err == 0 else "  <-- CHECK: counts differ from expected"))
    if np.nanpercentile(X.values, 99) > 100:
        X = np.log2(X.clip(lower=0) + 1); say("  Values were not log-scale: log2(x + 1) applied")
    sym = read_annot(af).reindex(X.index).fillna("")
    keep = ((sym != "") & ~sym.str.contains("///")).values
    X = X[keep].copy(); X["_m"] = X.mean(axis=1); X["_s"] = sym[keep].values
    X = X.sort_values("_m", ascending=False).drop_duplicates("_s").set_index("_s").drop(columns="_m")
    T, N = X.loc[:, lab == "T"].values, X.loc[:, lab == "N"].values
    t, p = stats.ttest_ind(T, N, axis=1, equal_var=False)
    G = pd.DataFrame({"log2FC": T.mean(1) - N.mean(1), "p": p}, index=X.index); G["fdr"] = bh(G.p.values)
    G["up"] = (G.log2FC > 0) & (G.fdr < 0.05)
    say(f"  {len(G):,} genes measured | {G.up.mean() * 100:.1f}% significantly up in tumors")
    d = ranking(h).drop_duplicates("symbol").set_index("symbol")
    common = G.index.intersection(d.index)
    Gc, dc = G.loc[common], d.loc[common]
    top = set(dc.index[dc.pct <= CUT]); hub_m = set(common) & hubs
    rest = set(common) - top - hub_m

    def rate(s):
        return Gc.loc[list(s), "up"].mean() * 100 if s else np.nan

    def fisher(s):
        a = int(Gc.loc[list(s), "up"].sum()); b = len(s) - a
        c = int(Gc.loc[list(rest), "up"].sum()); e = len(rest) - c
        return stats.fisher_exact([[a, b], [c, e]], alternative="greater")

    o_top, p_top = fisher(top); o_hub, p_hub = fisher(hub_m)
    sig = (dc.FDR < 0.05) & (Gc.fdr < 0.05)
    conc = (np.sign(dc.E[sig]) == np.sign(Gc.log2FC[sig])).mean() * 100
    rho = stats.spearmanr(dc.E, Gc.log2FC, nan_policy="omit").correlation
    r = {"dataset": gse, "platform": gpl, "tcga_histotype": h, "n_normal": int((lab == "N").sum()),
         "n_tumor": int((lab == "T").sum()), "genes_matched": len(common),
         "top2_measured": len(top), "pct_top2_up": rate(top), "OR_top2": o_top, "P_top2": p_top,
         "hubs_measured": len(hub_m), "pct_hubs_up": rate(hub_m), "OR_hubs": o_hub, "P_hubs": p_hub,
         "pct_background_up": rate(rest), "spearman_E_vs_GEO_log2FC": rho,
         "direction_concordance_pct (both FDR<0.05)": conc}
    res.append(r)
    say(f"  Top {CUT}% {h} genes up in GEO tumors: {r['pct_top2_up']:.1f}% (n={len(top)}) vs background "
        f"{r['pct_background_up']:.1f}% | OR {o_top:.2f}, P = {p_top:.1e}")
    say(f"  Multi-cancer hubs up: {r['pct_hubs_up']:.1f}% (n={len(hub_m)}) | OR {o_hub:.2f}, P = {p_hub:.1e}")
    say(f"  TCGA E vs GEO log2FC: Spearman {rho:.2f} | same direction in {conc:.1f}% of genes significant in both")
    for s in KEY:
        if s in G.index:
            keyrows.append({"dataset": gse, "symbol": s, "log2FC": G.loc[s, "log2FC"], "fdr": G.loc[s, "fdr"],
                            "hub": s in hubs, "top2_in_tcga": s in top})

if res:
    R = pd.DataFrame(res); R.to_csv(os.path.join(OUT, "N_geo_validation.csv"), index=False)
    K = pd.DataFrame(keyrows); K.to_csv(os.path.join(OUT, "N_geo_key_genes.csv"), index=False)
    say("\nKEY GENES (log2 fold change tumor vs normal)")
    if len(K):
        say(K.pivot(index="symbol", columns="dataset", values="log2FC").round(2).to_string())
        say(f"  Key genes up at FDR < 0.05: {int(((K.log2FC > 0) & (K.fdr < 0.05)).sum())} of {len(K)} gene-dataset pairs")
open(os.path.join(OUT, "N_GEO_REPORT.txt"), "w", encoding="utf-8").write("\n".join(REPORT))
say(f"\nSaved N_geo_validation.csv, N_geo_key_genes.csv, N_GEO_REPORT.txt in {OUT}")
