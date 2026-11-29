"""
ARBODHAM rebuild pipeline (follows the manuscript Methods)
==========================================================

Steps (run in order):
  python arbodham_rebuild.py inspect      # quick: sample counts per histotype, no big file read
  python arbodham_rebuild.py extract      # one pass over the TPM matrix: DE statistics + tumor matrices
  python arbodham_rebuild.py analyze Adrenal_gland   # one histotype (test first)
  python arbodham_rebuild.py analyze all             # all histotypes (skips finished ones)
  python arbodham_rebuild.py summarize    # headline counts, multi-cancer hubs, app/figure files

What it implements (Methods):
  * Expression: UCSC Toil TCGA + GTEx RSEM TPM (one pipeline, one unit), GENCODE v23.
  * Tumors: TCGA primary tumors of each histotype (_primary_site).
  * Normals: TCGA solid-tissue normals of the same site + GTEx normal tissue (mapping below).
  * Filter: mean tumor log2(TPM+1) > tau (0.08; 0.15 for cohorts with >= 500 tumors).
  * Network: Pearson r across tumor samples on log2(TPM+1); edge if |r| >= 0.70 (block-wise).
  * E = log2((mean_tumor_TPM + 0.001) / (mean_normal_TPM + 0.001))
  * S = -log10(FDR), Welch t-test on log2(TPM+1), Benjamini-Hochberg within histotype
  * C = betweenness centrality (sampled approximation for large graphs, seed fixed)
  * Each component min-max scaled within histotype; TMS_raw = (E + S + C) / 3;
    TMS_norm = (TMS_raw - min) / (max - min + 1e-4)
  * Prioritized in a histotype: TMS_norm >= 0.75; multi-cancer: prioritized in >= 3 histotypes.

Memory: designed for 16 GB RAM. Disk: about 3-5 GB in the work folder.
"""

import os
import sys
import gzip
import json
import time
import re

import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURATION — edit paths here if needed
# =============================================================================
RAW_DIR = os.environ.get("ARB_RAW", r"D:\ARBODHAM_REBUILD\raw_data")
WORK_DIR = os.environ.get("ARB_WORK", r"D:\ARBODHAM_REBUILD\work")
OUT_DIR = os.environ.get("ARB_OUT", r"D:\ARBODHAM_REBUILD\results")

TPM_FILE = os.path.join(RAW_DIR, "TcgaTargetGtex_rsem_gene_tpm.gz")
PHENO_FILE = os.path.join(RAW_DIR, "TcgaTargetGTEX_phenotype.txt.gz")
GTF_FILE = os.path.join(RAW_DIR, "gencode.v23.annotation.gtf.gz")

# Histotypes = Xena "_primary_site" values used in the original per-cancer split.
# For each: list of GTEx "_primary_site" values used as normal tissue (case-insensitive).
# Empty list = TCGA solid-tissue normals only. Proxies are marked and must be stated in Methods.
HISTOTYPES = {
    "Adrenal_gland":            ["Adrenal Gland"],
    "Bile_duct":                [],                          # TCGA normals only (GTEx has no bile duct)
    "Bladder":                  ["Bladder"],
    "Brain":                    ["Brain"],
    "Breast":                   ["Breast"],
    "Cervix":                   ["Cervix Uteri"],
    "Colon":                    ["Colon"],
    "Endometrium":              ["Uterus"],
    "Esophagus":                ["Esophagus"],
    "Eye":                      [],                          # no matched normal expected
    "Head_and_Neck_region":     [],                          # TCGA normals only
    "Kidney":                   ["Kidney"],
    "Lining_of_body_cavities":  [],                          # no matched normal expected
    "Liver":                    ["Liver"],
    "Lung":                     ["Lung"],
    "Lymphatic_tissue":         [],                          # no matched normal expected
    "Ovary":                    ["Ovary"],
    "Pancreas":                 ["Pancreas"],
    "Paraganglia":              ["Adrenal Gland"],           # PROXY: adrenal medulla origin
    "Prostate":                 ["Prostate"],
}

MIN_NORMALS = 5            # histotypes with fewer matched normals get no E/S (flagged)
TAU_SMALL, TAU_LARGE = 0.08, 0.15
LARGE_COHORT = 500         # tumors
CORR_THRESHOLD = 0.70
BLOCK = 400                # genes per correlation block
BETWEENNESS_K = 500        # sampled sources for approximate betweenness (exact if graph is small)
EXACT_BETWEENNESS_MAX_NODES = 3000
SEED = 42
PSEUDO = 0.001
EPS = 1e-4
TMS_THRESHOLD = 0.75
MIN_HISTOTYPES = 3
READ_CHUNK = 1000          # genes per chunk when reading the TPM matrix

# GENCODE v23 gene_type -> analysis biotype
EXCLUDED_CLASS = "small_or_structural_RNA"   # removed before networks and scoring


def biotype_class(gene_type):
    t = str(gene_type)
    if t == "protein_coding":
        return "protein-coding"
    if t == "miRNA":
        return "miRNA"
    if "pseudogene" in t:
        return "pseudogene"
    if t in {"lincRNA", "antisense", "sense_intronic", "sense_overlapping", "processed_transcript",
             "3prime_overlapping_ncrna", "macro_lncRNA", "bidirectional_promoter_lncRNA",
             "non_coding", "known_ncrna"}:
        return "lncRNA"
    if t in {"rRNA", "Mt_rRNA", "Mt_tRNA", "snRNA", "snoRNA", "scaRNA", "misc_RNA", "vaultRNA",
             "ribozyme", "sRNA", "scRNA"}:
        return EXCLUDED_CLASS
    return "other"   # IG/TR segments, TEC, etc.


# =============================================================================
# Helpers
# =============================================================================
def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ensure_dirs():
    for d in (WORK_DIR, OUT_DIR, os.path.join(WORK_DIR, "tumor"), os.path.join(OUT_DIR, "per_cancer"),
              os.path.join(OUT_DIR, "edges")):
        os.makedirs(d, exist_ok=True)


def load_phenotype():
    ph = pd.read_csv(PHENO_FILE, sep="\t", compression="gzip", encoding="latin-1", dtype=str)
    ph.columns = [c.strip() for c in ph.columns]
    need = {"sample", "_primary_site", "_sample_type", "_study"}
    missing = need - set(ph.columns)
    if missing:
        sys.exit(f"Phenotype file is missing columns {missing}. Columns found: {ph.columns.tolist()}")
    for c in need:
        ph[c] = ph[c].fillna("").str.strip()
    return ph


def tpm_header():
    with gzip.open(TPM_FILE, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    return header[0], header[1:]


def site_key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def sample_design(ph, matrix_samples):
    """Return {histotype: {'tumor': [...], 'normal_tcga': [...], 'normal_gtex': [...]}}."""
    in_matrix = set(matrix_samples)
    ph = ph[ph["sample"].isin(in_matrix)].copy()
    ph["site_k"] = ph["_primary_site"].map(site_key)
    design = {}
    for h, gtex_sites in HISTOTYPES.items():
        hk = site_key(h.replace("_", " "))
        tcga = ph[(ph["_study"] == "TCGA") & (ph["site_k"] == hk)]
        tumor = tcga.loc[tcga["_sample_type"] == "Primary Tumor", "sample"].tolist()
        n_tcga = tcga.loc[tcga["_sample_type"] == "Solid Tissue Normal", "sample"].tolist()
        gk = {site_key(s) for s in gtex_sites}
        n_gtex = ph.loc[(ph["_study"] == "GTEX") & (ph["site_k"].isin(gk)), "sample"].tolist()
        design[h] = {"tumor": tumor, "normal_tcga": n_tcga, "normal_gtex": n_gtex}
    return design


def load_gene_annotation():
    rows = []
    with gzip.open(GTF_FILE, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 8)
            if len(p) < 9 or p[2] != "gene":
                continue
            a = p[8]
            gid = re.search(r'gene_id "([^"]+)"', a).group(1)
            gname = re.search(r'gene_name "([^"]+)"', a)
            gtype = re.search(r'gene_type "([^"]+)"', a)
            rows.append((gid, gname.group(1) if gname else gid, gtype.group(1) if gtype else "unknown"))
    ann = pd.DataFrame(rows, columns=["gene_id", "symbol", "gene_type"]).drop_duplicates("gene_id")
    ann["biotype"] = ann["gene_type"].map(biotype_class)
    return ann.set_index("gene_id")


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.clip(ranked, 0, 1)
    out[ok] = res
    return out


def minmax(x):
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or hi - lo <= 0:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


# =============================================================================
# STEP 1: inspect
# =============================================================================
def step_inspect():
    ensure_dirs()
    log("Reading phenotype and TPM header...")
    ph = load_phenotype()
    gene_col, samples = tpm_header()
    log(f"TPM matrix: {len(samples):,} samples (first column '{gene_col}')")
    print("\nStudies in phenotype:", ph["_study"].value_counts().to_dict())
    print("\nSample types:", ph["_sample_type"].value_counts().head(12).to_dict())
    gtex_sites = sorted(ph.loc[ph["_study"] == "GTEX", "_primary_site"].unique())
    print("\nGTEx _primary_site values:", gtex_sites)
    design = sample_design(ph, samples)
    print(f"\n{'Histotype':<26}{'Tumor':>7}{'TCGA-N':>8}{'GTEx-N':>8}  Status")
    rows = []
    for h, d in design.items():
        nt, n1, n2 = len(d["tumor"]), len(d["normal_tcga"]), len(d["normal_gtex"])
        status = "OK" if n1 + n2 >= MIN_NORMALS else "NO MATCHED NORMAL (E,S not computable)"
        if nt == 0:
            status = "NO TUMORS FOUND - check site name"
        print(f"{h:<26}{nt:>7}{n1:>8}{n2:>8}  {status}")
        rows.append({"histotype": h, "tumor": nt, "normal_tcga": n1, "normal_gtex": n2, "status": status})
    tab = pd.DataFrame(rows)
    print(f"\nTotal tumors: {tab.tumor.sum():,} | TCGA normals: {tab.normal_tcga.sum():,} | "
          f"GTEx normals: {tab.normal_gtex.sum():,}")
    tab.to_csv(os.path.join(OUT_DIR, "sample_design.csv"), index=False)
    with open(os.path.join(WORK_DIR, "design.json"), "w") as f:
        json.dump(design, f)
    log("Reading GENCODE v23 annotation...")
    ann = load_gene_annotation()
    print("\nGENCODE v23 genes by analysis biotype:", ann["biotype"].value_counts().to_dict())
    ann.to_csv(os.path.join(WORK_DIR, "gene_annotation.csv"))
    log(f"Saved sample_design.csv in {OUT_DIR}. Send this output before running 'extract'.")


# =============================================================================
# STEP 2: extract (single pass over the TPM matrix)
# =============================================================================
def step_extract():
    ensure_dirs()
    from scipy import stats
    with open(os.path.join(WORK_DIR, "design.json")) as f:
        design = json.load(f)
    gene_col, samples = tpm_header()
    pos = {s: i for i, s in enumerate(samples)}

    # count genes (rows) once
    log("Counting genes in TPM file (one quick pass)...")
    with gzip.open(TPM_FILE, "rt") as fh:
        n_genes = sum(1 for _ in fh) - 1
    log(f"{n_genes:,} genes")

    needed = sorted({s for d in design.values() for k in ("tumor", "normal_tcga", "normal_gtex") for s in d[k]},
                    key=lambda s: pos[s])
    usecols = [gene_col] + needed

    mm, idx, acc = {}, {}, {}
    for h, d in design.items():
        if not d["tumor"]:
            continue
        nt = len(d["tumor"])
        mm[h] = np.lib.format.open_memmap(os.path.join(WORK_DIR, "tumor", f"{h}.npy"), mode="w+",
                                          dtype=np.float32, shape=(n_genes, nt))
        idx[h] = {"tumor": d["tumor"], "normal": d["normal_tcga"] + d["normal_gtex"]}
        acc[h] = {k: np.full(n_genes, np.nan) for k in
                  ("mean_tpm_t", "mean_tpm_n", "mean_log_t", "mean_log_n", "t", "df", "p")}
    genes = []
    row0 = 0
    log(f"Reading TPM matrix in chunks of {READ_CHUNK} genes ({len(needed):,} samples used)...")
    reader = pd.read_csv(TPM_FILE, sep="\t", compression="gzip", usecols=usecols, index_col=0,
                         chunksize=READ_CHUNK)
    for chunk in reader:
        chunk = chunk.astype(np.float32)
        tpm = np.clip(np.power(2.0, chunk.values, dtype=np.float32) - PSEUDO, 0, None)
        lg = np.log2(tpm + 1.0).astype(np.float32)
        cols = {s: i for i, s in enumerate(chunk.columns)}
        r1 = row0 + len(chunk)
        genes.extend(chunk.index.tolist())
        for h in mm:
            ti = [cols[s] for s in idx[h]["tumor"]]
            mm[h][row0:r1, :] = lg[:, ti]
            a = acc[h]
            a["mean_tpm_t"][row0:r1] = tpm[:, ti].mean(axis=1)
            a["mean_log_t"][row0:r1] = lg[:, ti].mean(axis=1)
            ni = [cols[s] for s in idx[h]["normal"]]
            if len(ni) >= MIN_NORMALS:
                x, y = lg[:, ti].astype(np.float64), lg[:, ni].astype(np.float64)
                m1, m2 = x.mean(1), y.mean(1)
                v1, v2 = x.var(1, ddof=1), y.var(1, ddof=1)
                n1, n2 = x.shape[1], y.shape[1]
                se2 = v1 / n1 + v2 / n2
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (m1 - m2) / np.sqrt(se2)
                    dfw = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
                p = 2 * stats.t.sf(np.abs(t), dfw)
                p[~np.isfinite(p)] = 1.0          # zero-variance genes: no evidence
                a["mean_tpm_n"][row0:r1] = tpm[:, ni].mean(axis=1)
                a["mean_log_n"][row0:r1] = m2
                a["t"][row0:r1], a["df"][row0:r1], a["p"][row0:r1] = t, dfw, p
        row0 = r1
        if (row0 // READ_CHUNK) % 5 == 0:
            log(f"  {row0:,} / {n_genes:,} genes")
    for h in mm:
        mm[h].flush()
        de = pd.DataFrame(acc[h], index=pd.Index(genes[:n_genes], name="gene_id"))
        de.to_csv(os.path.join(WORK_DIR, f"de_{h}.csv.gz"))
    pd.Series(genes, name="gene_id").to_csv(os.path.join(WORK_DIR, "gene_order.csv"), index=False)
    log("Extract finished.")


# =============================================================================
# STEP 3: analyze one histotype
# =============================================================================
def analyze_one(h):
    import networkx as nx
    out_csv = os.path.join(OUT_DIR, "per_cancer", f"{h}_TMS.csv")
    if os.path.exists(out_csv):
        log(f"{h}: already done -> skipping (delete {out_csv} to rerun)")
        return
    t0 = time.time()
    genes = pd.read_csv(os.path.join(WORK_DIR, "gene_order.csv"))["gene_id"].values
    ann = pd.read_csv(os.path.join(WORK_DIR, "gene_annotation.csv"), index_col=0)
    de = pd.read_csv(os.path.join(WORK_DIR, f"de_{h}.csv.gz"), index_col=0)
    X = np.load(os.path.join(WORK_DIR, "tumor", f"{h}.npy"), mmap_mode="r")
    n_t = X.shape[1]

    bt = ann.reindex(genes)["biotype"].fillna("other").values
    tau = TAU_LARGE if n_t >= LARGE_COHORT else TAU_SMALL
    mean_t = de["mean_log_t"].values
    keep = (mean_t > tau) & (bt != EXCLUDED_CLASS)
    sd = np.asarray(X.std(axis=1))
    keep &= sd > 0
    ki = np.where(keep)[0]
    g = genes[ki]
    log(f"{h}: {n_t} tumors | tau={tau} | genes kept {len(ki):,} of {len(genes):,}")

    # ---- network: block-wise Pearson, |r| >= threshold
    Z = np.asarray(X[ki, :], dtype=np.float32)
    Z -= Z.mean(axis=1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    src, dst, wts = [], [], []
    for s in range(0, len(ki), BLOCK):
        e = min(s + BLOCK, len(ki))
        R = Z[s:e] @ Z[s:].T                          # only j >= block start
        ii, jj = np.where(np.abs(R) >= CORR_THRESHOLD)
        m = (jj + s) > (ii + s)
        ii, jj = ii[m], jj[m]
        src.append((ii + s).astype(np.int32)); dst.append((jj + s).astype(np.int32))
        wts.append(R[ii, jj].astype(np.float32))
    del Z
    src, dst, wts = np.concatenate(src), np.concatenate(dst), np.concatenate(wts)
    log(f"{h}: network {len(src):,} edges (|r| >= {CORR_THRESHOLD})")
    np.savez_compressed(os.path.join(OUT_DIR, "edges", f"{h}_edges.npz"),
                        genes=g, src=src, dst=dst, r=wts)

    n = len(ki)
    degree = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
    pagerank = np.zeros(n); eig = np.zeros(n); btw = np.zeros(n)
    if len(src):
        G = nx.Graph()
        G.add_weighted_edges_from(zip(src.tolist(), dst.tolist(), np.abs(wts).tolist()))
        pr = nx.pagerank(G, weight="weight")
        for k, v in pr.items(): pagerank[k] = v
        try:
            # eigenvector centrality is defined on a connected graph: use the largest component
            lcc = max(nx.connected_components(G), key=len)
            ev = nx.eigenvector_centrality_numpy(G.subgraph(lcc), weight="weight")
            for k, v in ev.items(): eig[k] = abs(v)
        except Exception as ex:
            log(f"{h}: eigenvector failed ({ex}); set to 0")
        nn = G.number_of_nodes()
        if nn <= EXACT_BETWEENNESS_MAX_NODES:
            bc = nx.betweenness_centrality(G, normalized=True)
            bmode = "exact"
        else:
            bc = nx.betweenness_centrality(G, k=min(BETWEENNESS_K, nn), normalized=True, seed=SEED)
            bmode = f"approximate (k={min(BETWEENNESS_K, nn)}, seed={SEED})"
        for k, v in bc.items(): btw[k] = v
        del G
    else:
        bmode = "none (no edges)"
    log(f"{h}: centralities done; betweenness {bmode}")

    # ---- TMS components
    d = de.loc[g]
    has_normal = np.isfinite(d["p"].values).any()
    if has_normal:
        E = np.log2((d["mean_tpm_t"].values + PSEUDO) / (d["mean_tpm_n"].values + PSEUDO))
        fdr = bh_fdr(d["p"].values)
        S = -np.log10(np.clip(fdr, 1e-300, 1))
    else:
        E = np.full(n, np.nan); fdr = np.full(n, np.nan); S = np.full(n, np.nan)
    C = btw
    res = pd.DataFrame({
        "gene_id": g, "symbol": ann.reindex(g)["symbol"].fillna(pd.Series(g, index=g)).values,
        "gene_type": ann.reindex(g)["gene_type"].values, "biotype": bt[ki],
        "mean_tpm_tumor": d["mean_tpm_t"].values, "mean_tpm_normal": d["mean_tpm_n"].values,
        "log2fc_logscale": d["mean_log_t"].values - d["mean_log_n"].values,
        "E": E, "p": d["p"].values, "FDR": fdr, "S": S,
        "degree": degree, "pagerank": pagerank, "eigenvector": eig, "betweenness": C,
    })
    if has_normal:
        res["E_n"], res["S_n"], res["C_n"] = minmax(E), minmax(S), minmax(C)
        res["TMS_raw"] = (res["E_n"] + res["S_n"] + res["C_n"]) / 3
        lo, hi = res["TMS_raw"].min(), res["TMS_raw"].max()
        res["TMS_norm"] = (res["TMS_raw"] - lo) / (hi - lo + EPS)
        res["prioritized"] = (res["TMS_norm"] >= TMS_THRESHOLD).astype(int)
    else:
        for c in ("E_n", "S_n", "C_n", "TMS_raw", "TMS_norm"): res[c] = np.nan
        res["C_n"] = minmax(C)
        res["prioritized"] = 0
    res.insert(0, "histotype", h)
    res = res.sort_values("TMS_norm", ascending=False, na_position="last")
    res.to_csv(out_csv, index=False)

    # ---- QC
    from scipy.stats import spearmanr
    qc = {"histotype": h, "n_tumor": int(n_t), "has_matched_normal": bool(has_normal),
          "tau": tau, "genes_kept": int(n), "edges": int(len(src)), "betweenness": bmode,
          "nodes_with_edges": int((degree > 0).sum()),
          "median_log2fc_logscale": float(np.nanmedian(res["log2fc_logscale"])) if has_normal else None,
          "pct_FDR_lt_0.05": float((res["FDR"] < 0.05).mean() * 100) if has_normal else None,
          "n_prioritized": int(res["prioritized"].sum()),
          "n_prioritized_noncoding": int(((res["prioritized"] == 1) & (res["biotype"] != "protein-coding")).sum()),
          "spearman_degree_vs_expression": float(spearmanr(degree, mean_t[ki]).correlation),
          "spearman_TMS_vs_expression": float(spearmanr(res.set_index("gene_id").loc[g, "TMS_norm"],
                                                        mean_t[ki], nan_policy="omit").correlation) if has_normal else None,
          "minutes": round((time.time() - t0) / 60, 1)}
    for gene in ("MALAT1", "HNRNPK"):
        hit = res.reset_index(drop=True)
        w = np.where(hit["symbol"].values == gene)[0]
        qc[f"rank_{gene}"] = int(w[0]) + 1 if len(w) else None
    with open(os.path.join(OUT_DIR, "per_cancer", f"{h}_QC.json"), "w") as f:
        json.dump(qc, f, indent=2)
    log(f"{h}: QC " + json.dumps({k: qc[k] for k in ("median_log2fc_logscale", "n_prioritized",
                                                      "spearman_degree_vs_expression", "minutes")}))


def step_analyze(which):
    ensure_dirs()
    with open(os.path.join(WORK_DIR, "design.json")) as f:
        design = json.load(f)
    todo = [h for h in HISTOTYPES if design.get(h, {}).get("tumor")] if which == "all" else [which]
    for h in todo:
        if h not in HISTOTYPES:
            sys.exit(f"Unknown histotype '{h}'. Options: {list(HISTOTYPES)}")
        analyze_one(h)


# =============================================================================
# STEP 4: summarize
# =============================================================================
def step_summarize():
    pc = os.path.join(OUT_DIR, "per_cancer")
    frames = [pd.read_csv(os.path.join(pc, f)) for f in sorted(os.listdir(pc)) if f.endswith("_TMS.csv")]
    if not frames:
        sys.exit("No per-cancer results yet. Run 'analyze' first.")
    allr = pd.concat(frames, ignore_index=True)
    qcs = [json.load(open(os.path.join(pc, f))) for f in sorted(os.listdir(pc)) if f.endswith("_QC.json")]
    qc = pd.DataFrame(qcs)
    qc.to_csv(os.path.join(OUT_DIR, "QC_summary.csv"), index=False)

    pr = allr[allr["prioritized"] == 1]
    rec = pr.groupby("gene_id").agg(symbol=("symbol", "first"), biotype=("biotype", "first"),
                                    n_histotypes=("histotype", "nunique"),
                                    mean_TMS=("TMS_norm", "mean"),
                                    histotypes=("histotype", lambda x: ";".join(sorted(x))))
    rec = rec.sort_values(["n_histotypes", "mean_TMS"], ascending=False)
    rec.to_csv(os.path.join(OUT_DIR, "prioritized_genes_recurrence.csv"))
    hubs = rec[rec["n_histotypes"] >= MIN_HISTOTYPES]
    hubs.to_csv(os.path.join(OUT_DIR, "multi_cancer_hubs.csv"))

    # app-compatible file (same columns as the old INDIVIDUAL_CANCER_MASTERS.csv)
    app = pd.DataFrame({"cancer_type": allr["histotype"], "gene": allr["symbol"], "biotype": allr["biotype"],
                        "triple_metric_score": (allr["TMS_norm"] * 100).round(4)})
    app.to_csv(os.path.join(OUT_DIR, "INDIVIDUAL_CANCER_MASTERS_v2.csv"), index=False)

    nc = rec[rec["biotype"] != "protein-coding"]
    lines = [
        "ARBODHAM rebuild — headline numbers",
        "=" * 40,
        f"Histotypes analyzed: {allr['histotype'].nunique()} "
        f"(with matched normals: {int(qc['has_matched_normal'].sum())})",
        f"Tumor profiles: {int(qc['n_tumor'].sum()):,}",
        f"Genes scored (union): {allr['gene_id'].nunique():,}",
        f"Prioritized gene-histotype pairs (TMS_norm >= {TMS_THRESHOLD}): {len(pr):,}",
        f"Unique prioritized genes: {len(rec):,}",
        f"  non-coding: {len(nc):,} ({len(nc) / max(len(rec), 1) * 100:.2f}%)",
        "  by biotype: " + ", ".join(f"{k} {v}" for k, v in rec['biotype'].value_counts().items()),
        f"Multi-cancer hubs (>= {MIN_HISTOTYPES} histotypes): {len(hubs):,}",
        "",
        "Top 15 multi-cancer hubs:",
        hubs.head(15)[["symbol", "biotype", "n_histotypes", "mean_TMS"]].to_string(),
        "",
        "Histotypes without matched normals (E and S not computed): "
        + ", ".join(qc.loc[~qc["has_matched_normal"], "histotype"]) if (~qc["has_matched_normal"]).any()
        else "All histotypes had matched normals.",
    ]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT_DIR, "HEADLINE_NUMBERS.txt"), "w", encoding="utf-8").write(txt)
    log(f"Summary files written to {OUT_DIR}")


# =============================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    step = sys.argv[1].lower()
    if step == "inspect":
        step_inspect()
    elif step == "extract":
        step_extract()
    elif step == "analyze":
        step_analyze(sys.argv[2] if len(sys.argv) > 2 else "all")
    elif step == "summarize":
        step_summarize()
    else:
        sys.exit(__doc__)
