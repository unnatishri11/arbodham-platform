"""ARBODHAM robustness checks (section L).

  python robustness.py            # all four checks (quick ones first)
  python robustness.py seeds cn   # only the named checks: seeds, cn, threshold, tcga

L3 seeds     : betweenness approximation stability (seeds 1 and 2 vs the original seed 42)
L4 cn        : FAM83H-AS1 copy number, using FAM83H GISTIC calls as a proxy for the shared 8q24.3 locus
L2 threshold : network rebuilt at |r| >= 0.65 and >= 0.75 for the 4 histotypes with the smallest networks
L1 tcga      : E and S recomputed against TCGA solid-tissue normals only (histotypes with >= 10), hubs recounted
Outputs: results\\validation\\L*_*.csv and L_ROBUSTNESS_REPORT.txt
"""
import os, sys, json, glob, time
import numpy as np, pandas as pd
from scipy import stats

B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
PC, WORK, OUT = os.path.join(B, "results", "per_cancer"), os.path.join(B, "work"), os.path.join(B, "results", "validation")
EDGES, EXT = os.path.join(B, "results", "edges"), os.path.join(B, "external")
TPM = os.path.join(B, "raw_data", "TcgaTargetGtex_rsem_gene_tpm.gz")
SCORABLE = ("protein-coding", "lncRNA", "miRNA")
CUT, MIN_H, PSEUDO, EPS = 2, 3, 0.001, 1e-4
MIN_TCGA_N, N_THRESH_H, BLOCK = 10, 4, 400
KEY = ["BUB1", "TPX2", "KIF11", "CDK1", "PLK1", "FAM83H", "FAM83H-AS1", "EXOSC4", "COL11A1", "CXCL10"]
SEL = [a.lower() for a in sys.argv[1:]] or ["seeds", "cn", "threshold", "tcga"]
REPORT = []


def say(s=""):
    print(s, flush=True); REPORT.append(str(s))


def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); ok = np.isfinite(p); pv = p[ok]; n = len(pv)
    if n:
        o = np.argsort(pv); r = np.empty(n)
        r[o] = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]; q[ok] = np.clip(r, 0, 1)
    return q


def score(E, S, C, mask):
    """Rank-normalized equal-weight TMS (same as rescore_v2); NaN outside mask."""
    out = np.full(len(E), np.nan)
    if mask.sum() == 0:
        return out
    rk = lambda v: pd.Series(np.asarray(v, float)[mask]).rank(pct=True, method="average").values
    raw = (rk(E) + rk(S) + rk(C)) / 3
    out[mask] = (raw - raw.min()) / (raw.max() - raw.min() + EPS)
    return out


def top_set(ids, t):
    m = np.isfinite(t); n = int(m.sum()); k = int(np.floor(CUT * n / 100 + 1e-9))
    order = np.argsort(-t[m], kind="stable")
    return set(np.asarray(ids)[m][order[:k]])


def hubs_of(sets):
    c = pd.Series([g for s in sets.values() for g in s]).value_counts()
    return set(c[c >= MIN_H].index)


def compare(d, t_new, mask):
    ids = d.gene_id.values
    o, n = top_set(ids, d.TMS_norm.values), top_set(ids, t_new)
    rho = stats.spearmanr(d.TMS_norm.values[mask], t_new[mask]).correlation
    return {"spearman_TMS": rho, "top2_retained_pct": 100 * len(o & n) / max(len(o), 1), "n_top2": len(o)}


def betweenness(n_nodes, src, dst, seed):
    import networkx as nx
    G = nx.Graph(); G.add_edges_from(zip(src.tolist(), dst.tolist()))   # as in the pipeline: nodes with edges only
    nn = G.number_of_nodes()
    if nn <= 3000:
        bc = nx.betweenness_centrality(G, normalized=True)
    else:
        bc = nx.betweenness_centrality(G, k=500, normalized=True, seed=seed)
    b = np.zeros(n_nodes)
    for k_, v in bc.items():
        b[k_] = v
    return b, nn


# ---------------------------------------------------------------- load
os.makedirs(OUT, exist_ok=True)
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
orig_sets = {h: top_set(d.gene_id.values, d.TMS_norm.values) for h, d in P.items()}
orig_hubs = hubs_of(orig_sets)
sym = ann["symbol"].to_dict()
say(f"Scored histotypes: {len(P)} | original top-{CUT}% hubs (>= {MIN_H} histotypes): {len(orig_hubs)}")
chk = {h: stats.spearmanr(d.TMS_norm[d["mask"]], score(d.E.values, d.S.values, d.betweenness.values, d["mask"].values)[d["mask"].values]).correlation for h, d in P.items()}
say(f"Sanity check, recomputed vs saved TMS (Spearman, min across histotypes): {min(chk.values()):.4f}")
qc = {}
for h in P:
    qf = os.path.join(PC, f"{h}_QC.json")
    qc[h] = json.load(open(qf)) if os.path.exists(qf) else {}
by_size = sorted(P, key=lambda h: qc[h].get("edges", 1e12))

# ---------------------------------------------------------------- L3 seeds
if "seeds" in SEL:
    say("\n" + "=" * 70 + "\nL3. BETWEENNESS APPROXIMATION STABILITY (seeds 1, 2 vs 42)\n" + "=" * 70)
    rows = []
    approx = [h for h in by_size if qc[h].get("nodes_with_edges", 0) > 3000][:3]   # exact betweenness needs no check
    say("  Histotypes: " + ", ".join(approx))
    for h in approx:
        t0 = time.time(); d = P[h]
        z = np.load(os.path.join(EDGES, f"{h}_edges.npz"), allow_pickle=True)
        g = np.asarray(z["genes"]).astype(str); pos = pd.Series(np.arange(len(g)), index=g)
        orig_b = d.set_index("gene_id").betweenness.reindex(g).values
        for seed in (1, 2):
            b, nn = betweenness(len(g), z["src"], z["dst"], seed)
            bb = pd.Series(b, index=g).reindex(d.gene_id).values
            m = d["mask"].values
            r = compare(d, score(d.E.values, d.S.values, bb, m), m)
            r.update({"histotype": h, "seed": seed, "nodes_with_edges": nn,
                      "spearman_betweenness": stats.spearmanr(orig_b, b).correlation})
            rows.append(r)
            say(f"  {h} seed {seed}: betweenness rho {r['spearman_betweenness']:.3f} | TMS rho {r['spearman_TMS']:.4f} | "
                f"top-2% retained {r['top2_retained_pct']:.1f}% ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "L3_betweenness_seeds.csv"), index=False)

# ---------------------------------------------------------------- L4 copy number
if "cn" in SEL:
    say("\n" + "=" * 70 + "\nL4. FAM83H-AS1 COPY NUMBER (FAM83H GISTIC calls as locus proxy)\n" + "=" * 70)
    cf = glob.glob(os.path.join(EXT, "Gistic2*by_genes*"))
    ids = {s: ann.index[ann.symbol == s].tolist() for s in ("FAM83H-AS1", "FAM83H")}
    if not cf or not ids["FAM83H-AS1"] or not ids["FAM83H"]:
        say("  Skipped: GISTIC file or FAM83H/FAM83H-AS1 annotation not found.")
    else:
        cn = pd.read_csv(cf[0], sep="\t", index_col=0, compression="gzip" if cf[0].endswith(".gz") else None)
        cn.columns = [c[:15] for c in cn.columns]
        say(f"  FAM83H-AS1 row in GISTIC: {'yes' if 'FAM83H-AS1' in cn.index else 'no (proxy used)'}")
        a_id, h_id = ids["FAM83H-AS1"][0], ids["FAM83H"][0]
        rows = []
        for h in sorted(P):
            tum = [t[:15] for t in design[h]["tumor"]]
            common = [t for t in tum if t in cn.columns]
            if len(common) < 20 or "FAM83H" not in cn.index:
                continue
            X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
            col = [tum.index(t) for t in common]
            c = cn.loc["FAM83H", common].astype(float).values
            ea = np.asarray(X[gpos[a_id], col], float); eh = np.asarray(X[gpos[h_id], col], float)
            if np.std(c) == 0 or np.std(ea) == 0:
                continue
            ra = stats.spearmanr(c, ea); gain = c >= 1
            diff = ea[gain].mean() - ea[~gain].mean() if 0 < gain.sum() < len(c) else np.nan
            rows.append({"histotype": h, "n": len(common), "pct_gain": gain.mean() * 100, "pct_amp": (c >= 2).mean() * 100,
                         "rho_AS1_expr_vs_locus_CN": ra.correlation, "p": ra.pvalue,
                         "AS1_log2_diff_gain_vs_not": diff, "rho_AS1_vs_FAM83H_expr": stats.spearmanr(ea, eh).correlation,
                         "AS1_prioritized_here": a_id in orig_sets.get(h, set())})
        if rows:
            L4 = pd.DataFrame(rows); L4["fdr"] = bh(L4.p.values)
            L4.to_csv(os.path.join(OUT, "L4_FAM83H_AS1_copy_number.csv"), index=False)
            say(L4.round(3).to_string(index=False))
            say(f"  Median: gain {L4.pct_gain.median():.1f}% of tumors | rho(expr, CN) {L4.rho_AS1_expr_vs_locus_CN.median():.2f} | "
                f"FDR < 0.05 in {(L4.fdr < 0.05).sum()} of {len(L4)} histotypes | rho with FAM83H expression "
                f"{L4.rho_AS1_vs_FAM83H_expr.median():.2f}")

# ---------------------------------------------------------------- L2 thresholds
if "threshold" in SEL:
    say("\n" + "=" * 70 + f"\nL2. NETWORK THRESHOLD (|r| >= 0.65 and >= 0.75 vs 0.70), {N_THRESH_H} smallest networks\n" + "=" * 70)
    rows = []
    for h in by_size[:N_THRESH_H]:
        d = P[h]; X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
        idx = gpos.reindex(d.gene_id).values.astype(int)
        Z = np.asarray(X[idx, :], dtype=np.float32); Z -= Z.mean(1, keepdims=True); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        for thr in (0.65, 0.75):
            t0 = time.time(); src, dst = [], []
            for s in range(0, len(idx), BLOCK):
                R = Z[s:s + BLOCK] @ Z[s:].T
                ii, jj = np.where(np.abs(R) >= thr); m = jj > ii
                src.append((ii[m] + s).astype(np.int32)); dst.append((jj[m] + s).astype(np.int32))
            src, dst = np.concatenate(src), np.concatenate(dst)
            if len(src) > 6_000_000:
                say(f"  {h} |r| >= {thr}: {len(src):,} edges -> too large for this check, skipped"); continue
            b, nn = betweenness(len(idx), src, dst, 42)
            m = d["mask"].values
            r = compare(d, score(d.E.values, d.S.values, b, m), m)
            r.update({"histotype": h, "threshold": thr, "edges": len(src), "edges_at_0.70": qc[h].get("edges"),
                      "spearman_betweenness": stats.spearmanr(d.betweenness.values, b).correlation})
            rows.append(r)
            say(f"  {h} |r| >= {thr}: {len(src):,} edges | betweenness rho {r['spearman_betweenness']:.3f} | TMS rho "
                f"{r['spearman_TMS']:.3f} | top-2% retained {r['top2_retained_pct']:.1f}% ({(time.time() - t0) / 60:.1f} min)")
        del Z
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "L2_network_threshold.csv"), index=False)

# ---------------------------------------------------------------- L1 TCGA-only normals
if "tcga" in SEL:
    say("\n" + "=" * 70 + f"\nL1. TCGA-ONLY NORMALS (histotypes with >= {MIN_TCGA_N} TCGA normals)\n" + "=" * 70)
    hs = [h for h in P if len(design[h]["normal_tcga"]) >= MIN_TCGA_N]
    say("  Rescored: " + ", ".join(f"{h} ({len(design[h]['normal_tcga'])})" for h in hs))
    say("  Kept as original (too few TCGA normals): " + ", ".join(sorted(set(P) - set(hs))))
    cache = os.path.join(WORK, "tcga_normal_stats.npz")
    if os.path.exists(cache):
        st = dict(np.load(cache, allow_pickle=True))
    else:
        import gzip
        with gzip.open(TPM, "rt") as fh:
            gcol = fh.readline().split("\t")[0]
        need = sorted({s for h in hs for s in design[h]["normal_tcga"]})
        n_g = len(genes); st = {}
        for h in hs:
            st[f"{h}_mtpm"] = np.full(n_g, np.nan); st[f"{h}_mlog"] = np.full(n_g, np.nan); st[f"{h}_vlog"] = np.full(n_g, np.nan)
        say(f"  Reading TCGA normal columns from the TPM file ({len(need)} samples; about 1 hour)...")
        row0, t0 = 0, time.time()
        for chunk in pd.read_csv(TPM, sep="\t", compression="gzip", usecols=[gcol] + need, index_col=0, chunksize=2000):
            v = chunk.values.astype(np.float64); tpm = np.clip(2.0 ** v - PSEUDO, 0, None); lg = np.log2(tpm + 1)
            cols = {s: i for i, s in enumerate(chunk.columns)}; r1 = row0 + len(chunk)
            for h in hs:
                ci = [cols[s] for s in design[h]["normal_tcga"]]
                st[f"{h}_mtpm"][row0:r1] = tpm[:, ci].mean(1); st[f"{h}_mlog"][row0:r1] = lg[:, ci].mean(1)
                st[f"{h}_vlog"][row0:r1] = lg[:, ci].var(1, ddof=1)
            row0 = r1
            if (row0 // 2000) % 10 == 0:
                say(f"    {row0:,} genes ({(time.time() - t0) / 60:.0f} min)")
        np.savez(cache, **st)
    rows, new_sets = [], dict(orig_sets)
    for h in hs:
        d = P[h]; idx = gpos.reindex(d.gene_id).values.astype(int)
        X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
        o = np.argsort(idx); Xt = np.empty((len(idx), X.shape[1])); Xt[o] = np.asarray(X[idx[o], :], dtype=np.float64)
        n1, n2 = Xt.shape[1], len(design[h]["normal_tcga"])
        m1, v1 = Xt.mean(1), Xt.var(1, ddof=1)
        m2, v2, mt2 = st[f"{h}_mlog"][idx], st[f"{h}_vlog"][idx], st[f"{h}_mtpm"][idx]
        se2 = v1 / n1 + v2 / n2
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (m1 - m2) / np.sqrt(se2); dfw = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
            p = 2 * stats.t.sf(np.abs(t), dfw)
        p[~np.isfinite(p)] = 1.0
        E = np.log2((d.mean_tpm_tumor.values + PSEUDO) / (mt2 + PSEUDO)); S = -np.log10(np.clip(bh(p), 1e-300, 1))
        mask = d["mask"].values & np.isfinite(E)
        t_new = score(E, S, d.betweenness.values, mask)
        new_sets[h] = top_set(d.gene_id.values, t_new)
        r = compare(d, t_new, mask)
        r.update({"histotype": h, "n_tcga_normals": n2, "spearman_E": stats.spearmanr(d.E.values[mask], E[mask]).correlation,
                  "median_log2FC_tcga_only": float(np.nanmedian(m1 - m2))})
        rows.append(r)
        say(f"  {h}: E rho {r['spearman_E']:.3f} | TMS rho {r['spearman_TMS']:.3f} | top-2% retained {r['top2_retained_pct']:.1f}%")
    L1 = pd.DataFrame(rows); L1.to_csv(os.path.join(OUT, "L1_tcga_only_normals.csv"), index=False)
    new_hubs = hubs_of(new_sets)
    kept = orig_hubs & new_hubs
    say(f"\n  Hubs: original {len(orig_hubs)} | TCGA-only {len(new_hubs)} | shared {len(kept)} "
        f"({100 * len(kept) / max(len(orig_hubs), 1):.1f}% of original retained; Jaccard {len(kept) / max(len(orig_hubs | new_hubs), 1):.3f})")
    say(f"  Median across rescored histotypes: TMS rho {L1.spearman_TMS.median():.3f} | top-2% retained {L1.top2_retained_pct.median():.1f}%")
    keyid = {s: ann.index[ann.symbol == s].tolist() for s in KEY}
    say("  Key genes still hubs: " + ", ".join(f"{s} {'yes' if any(i in new_hubs for i in ids) else ('no' if any(i in orig_hubs for i in ids) else 'n/a')}"
                                              for s, ids in keyid.items()))
    pd.DataFrame({"gene_id": sorted(orig_hubs | new_hubs)}).assign(
        symbol=lambda x: x.gene_id.map(sym), original=lambda x: x.gene_id.isin(orig_hubs), tcga_only=lambda x: x.gene_id.isin(new_hubs)
    ).to_csv(os.path.join(OUT, "L1_hubs_tcga_only.csv"), index=False)

open(os.path.join(OUT, "L_ROBUSTNESS_REPORT.txt"), "a", encoding="utf-8").write("\n".join(REPORT) + "\n")
say(f"\nSaved L*_*.csv and L_ROBUSTNESS_REPORT.txt in {OUT}")
