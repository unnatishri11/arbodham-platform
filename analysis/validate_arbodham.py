"""ARBODHAM validation - priority 1 (sections A-E). Outputs in results\validation."""
import os, sys, glob, json
import numpy as np
import pandas as pd

BASE = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
PC = os.path.join(BASE, "results", "per_cancer")
WORK = os.path.join(BASE, "work")
OUT = os.path.join(BASE, "results", "validation")
EXT = os.path.join(BASE, "external")
DRIVER_GLOBS = ["cancer_gene_census*.csv", "Census_all*.csv", "Compendium_Cancer_Genes*.tsv", "*IntOGen*.tsv",
                "*intogen*.tsv", "drivers*.csv", "drivers*.tsv"]
DEPMAP_EFFECT_GLOB = "CRISPRGeneEffect*.csv"
DEPMAP_MODEL_GLOB = "Model*.csv"
CUTOFFS = (1, 2, 3, 5)
MAIN_CUTOFF = 2
MIN_HISTO = 3
N_PERM = 1000
N_BOOT = 200
SEED = 42
DEP_THRESHOLD = -0.5
S_GENES = """MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 MLF1IP CENPU HELLS RFC2
RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM
CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8""".split()
G2M_GENES = """HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 FAM64A PIMREG
SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 HN1 JPT1 CDC20 TTK CDC25C
KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3
GAS2L3 CBX5 CENPA""".split()
CC_GENES = set(S_GENES + G2M_GENES)
PROLIF_R = 0.5
LINEAGE = {
    "Adrenal_gland": ["adrenal"], "Bile_duct": ["biliary"], "Bladder": ["bladder"], "Brain": ["cns", "brain"],
    "Breast": ["breast"], "Cervix": ["cervix"], "Colon": ["bowel", "colorectal"], "Endometrium": ["uterus"],
    "Esophagus": ["esophagus"], "Head_and_Neck_region": ["head and neck"], "Kidney": ["kidney"],
    "Liver": ["liver"], "Lung": ["lung"], "Ovary": ["ovary"], "Pancreas": ["pancreas"],
    "Paraganglia": ["peripheral nervous", "adrenal"], "Prostate": ["prostate"],
}
rng = np.random.default_rng(SEED)
REPORT = []

def say(s=""):
    print(s, flush=True); REPORT.append(str(s))

def find(globs):
    for g in ([globs] if isinstance(globs, str) else globs):
        hits = sorted(glob.glob(os.path.join(EXT, g)))
        if hits:
            return hits[0]
    return None

def load_scores():
    frames = []
    for f in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
        d = pd.read_csv(f)
        if "scorable" not in d.columns or d["scorable"].sum() == 0:
            continue
        d = d[d["scorable"] == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
        d["pct_rank"] = (np.arange(len(d)) + 1) / len(d) * 100
        frames.append(d)
    if not frames:
        sys.exit("No scored histotypes found. Run rescore_v2.py first.")
    return pd.concat(frames, ignore_index=True)

def recurrence(sel):
    return (sel.groupby("gene_id").agg(symbol=("symbol", "first"), biotype=("biotype", "first"),
                                       n_histotypes=("histotype", "nunique"), mean_TMS=("TMS_norm", "mean"),
                                       histotypes=("histotype", lambda x: ";".join(sorted(x))))
            .sort_values(["n_histotypes", "mean_TMS"], ascending=False))

def section_A(allr):
    say("\n" + "=" * 78 + "\nA. CUT-OFF COMPARISON (top % of scored genes per histotype)\n" + "=" * 78)
    nh = allr["histotype"].nunique(); rows, core = [], None
    for p in CUTOFFS:
        r = recurrence(allr[allr["pct_rank"] <= p])
        hubs = r[r["n_histotypes"] >= MIN_HISTO]; lh = hubs[hubs["biotype"] != "protein-coding"]
        rows.append({"top_pct": p, "genes_per_histotype": round((allr["pct_rank"] <= p).sum() / nh),
                     "unique_genes": len(r), "noncoding": int((r["biotype"] != "protein-coding").sum()),
                     "multi_cancer_hubs": len(hubs), "lncRNA_hubs": len(lh)})
        r.to_csv(os.path.join(OUT, f"recurrence_top{p}pct.csv"))
        say(f"\nTop {p}%: {rows[-1]}")
        say("  lncRNA hubs: " + (", ".join(f"{s}({n})" for s, n in zip(lh["symbol"].head(25), lh["n_histotypes"].head(25))) or "none"))
        top = set(r.head(50)["symbol"]); core = top if core is None else core & top
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "A_cutoff_comparison.csv"), index=False)
    say(f"\nStable core (in the top-50 hubs at every cut-off, n={len(core)}): " + ", ".join(sorted(core)))

def section_B(allr):
    say("\n" + "=" * 78 + "\nB. PROLIFERATION CHECK\n" + "=" * 78)
    go = os.path.join(WORK, "gene_order.csv"); ann_f = os.path.join(WORK, "gene_annotation.csv")
    if not (os.path.exists(go) and os.path.exists(ann_f)):
        say("Skipped: work/gene_order.csv or gene_annotation.csv not found."); return None
    genes = pd.read_csv(go)["gene_id"].values
    sym = pd.read_csv(ann_f, index_col=0).reindex(genes)["symbol"].fillna("").values
    cc_idx = np.where(np.isin(sym, list(CC_GENES)))[0]
    say(f"Cell-cycle genes found in annotation: {len(cc_idx)} of {len(CC_GENES)} names")
    if len(cc_idx) < 10:
        say("Skipped: too few cell-cycle genes matched by symbol."); return None
    from scipy.stats import rankdata
    corr_rows = []
    for h in sorted(allr["histotype"].unique()):
        f = os.path.join(WORK, "tumor", f"{h}.npy")
        if not os.path.exists(f):
            continue
        X = np.load(f, mmap_mode="r")
        cc = np.asarray(X[cc_idx, :], dtype=np.float64); cc = cc[cc.std(axis=1) > 0]
        score = ((cc - cc.mean(1, keepdims=True)) / cc.std(1, keepdims=True)).mean(0)
        sc = allr[allr["histotype"] == h]
        pos = pd.Series(np.arange(len(genes)), index=genes).reindex(sc["gene_id"]).dropna().astype(int)
        Yr = rankdata(np.asarray(X[pos.values, :], dtype=np.float64), axis=1).astype(np.float64)
        sr = pd.Series(score).rank().values
        Yr -= Yr.mean(1, keepdims=True); sr = sr - sr.mean()
        den = np.sqrt((Yr ** 2).sum(1) * (sr ** 2).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (Yr @ sr) / den
        corr_rows.append(pd.DataFrame({"histotype": h, "gene_id": pos.index, "prolif_r": r}))
        print(f"  proliferation correlations done: {h}", flush=True)
    if not corr_rows:
        say("Skipped: no tumor matrices found in work/tumor/."); return None
    allp = allr.merge(pd.concat(corr_rows, ignore_index=True), on=["histotype", "gene_id"], how="left")
    allp["prolif_linked"] = (allp["prolif_r"] >= PROLIF_R).astype(int)
    top = allp[allp["pct_rank"] <= MAIN_CUTOFF]
    say(f"Among top-{MAIN_CUTOFF}% genes: {top['prolif_linked'].mean() * 100:.1f}% proliferation-linked "
        f"(r >= {PROLIF_R}) vs {allp['prolif_linked'].mean() * 100:.1f}% of all scored genes")
    r = recurrence(top)
    r["median_prolif_r"] = top.groupby("gene_id")["prolif_r"].median().reindex(r.index).values
    hubs = r[r["n_histotypes"] >= MIN_HISTO].copy()
    hubs["proliferation_linked"] = (hubs["median_prolif_r"] >= PROLIF_R).astype(int)
    non = hubs[hubs["proliferation_linked"] == 0]
    say(f"Multi-cancer hubs at top {MAIN_CUTOFF}%: {len(hubs)} | proliferation-linked {int(hubs['proliferation_linked'].sum())} "
        f"| NOT proliferation-linked {len(non)}")
    say("Top non-proliferation hubs (candidate novel regulators):")
    say(non.head(30)[["symbol", "biotype", "n_histotypes", "mean_TMS", "median_prolif_r"]].round(3).to_string())
    hubs.to_csv(os.path.join(OUT, f"B_hubs_top{MAIN_CUTOFF}pct_proliferation.csv"))
    allp[["histotype", "gene_id", "symbol", "prolif_r"]].to_csv(os.path.join(OUT, "B_gene_proliferation_r.csv.gz"), index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.hist(allp["prolif_r"].dropna(), bins=60, color="#c7cdd4", label="all scored genes", density=True)
        ax.hist(top["prolif_r"].dropna(), bins=60, color="#2f6db5", alpha=0.7, label=f"top {MAIN_CUTOFF}%", density=True)
        ax.axvline(PROLIF_R, color="k", lw=0.8, ls="--")
        ax.set_xlabel("Spearman r with proliferation score"); ax.set_ylabel("density"); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "B_proliferation_hist.png"), dpi=300); plt.close(fig)
    except Exception as ex:
        say(f"(figure skipped: {ex})")
    return allp

def section_C(allr):
    say("\n" + "=" * 78 + f"\nC. RECURRENCE NULL MODEL ({N_PERM} within-histotype permutations, top {MAIN_CUTOFF}%)\n" + "=" * 78)
    obs = (recurrence(allr[allr["pct_rank"] <= MAIN_CUTOFF])["n_histotypes"] >= MIN_HISTO).sum()
    universe = allr.groupby("histotype")["gene_id"].apply(np.array).to_dict()
    k = {h: int((allr[allr["histotype"] == h]["pct_rank"] <= MAIN_CUTOFF).sum()) for h in universe}
    codes = {g: i for i, g in enumerate(pd.unique(allr["gene_id"]))}
    uni = {h: np.array([codes[g] for g in v]) for h, v in universe.items()}
    null = np.empty(N_PERM, dtype=int)
    for i in range(N_PERM):
        cnt = np.zeros(len(codes), dtype=np.int16)
        for h, arr in uni.items():
            cnt[rng.choice(arr, size=k[h], replace=False)] += 1
        null[i] = (cnt >= MIN_HISTO).sum()
    p = (np.sum(null >= obs) + 1) / (N_PERM + 1)
    say(f"Observed multi-cancer hubs: {obs} | null mean {null.mean():.1f} (95th pct {np.percentile(null, 95):.0f}, "
        f"max {null.max()}) | empirical P = {p:.4f} | fold enrichment {obs / max(null.mean(), 1e-9):.1f}x")
    json.dump({"observed": int(obs), "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)),
               "null_max": int(null.max()), "p": float(p)}, open(os.path.join(OUT, "C_null_model.json"), "w"), indent=2)

def auc_pr(score, label):
    from sklearn.metrics import roc_auc_score, average_precision_score
    m = np.isfinite(score); s, y = score[m], label[m]
    if y.sum() < 3 or y.sum() == len(y):
        return np.nan, np.nan
    return roc_auc_score(y, s), average_precision_score(y, s)

def boot_ci(score, label, n=N_BOOT):
    idx = np.arange(len(score)); vals = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True); vals.append(auc_pr(score[b], label[b]))
    return np.nanpercentile(np.array(vals, dtype=float), [2.5, 97.5], axis=0)

RANKERS = {"TMS": "TMS_norm", "E only": "E", "S only": "S", "C only (betweenness)": "betweenness",
           "Degree": "degree", "PageRank": "pagerank"}

def benchmark(allr, labels_by_h, name):
    rows = []
    for h, lab in labels_by_h.items():
        d = allr[allr["histotype"] == h]; y = d["symbol"].isin(lab).values.astype(int)
        if y.sum() < 5:
            continue
        for rk, col in RANKERS.items():
            a, p = auc_pr(d[col].values.astype(float), y)
            rows.append({"reference": name, "histotype": h, "ranker": rk, "AUROC": a, "AUPRC": p,
                         "n_pos": int(y.sum()), "n": len(y), "baseline_AUPRC": y.mean()})
        a, p = auc_pr(rng.permutation(len(y)).astype(float), y)
        rows.append({"reference": name, "histotype": h, "ranker": "Random", "AUROC": a, "AUPRC": p,
                     "n_pos": int(y.sum()), "n": len(y), "baseline_AUPRC": y.mean()})
    res = pd.DataFrame(rows)
    if res.empty:
        say(f"  {name}: not enough positives in any histotype."); return res
    summ = res.groupby("ranker")[["AUROC", "AUPRC"]].mean().sort_values("AUROC", ascending=False)
    pooled = allr[allr["histotype"].isin(res["histotype"].unique())].copy()
    pooled["y"] = [s in labels_by_h.get(h, set()) for s, h in zip(pooled["symbol"], pooled["histotype"])]
    say(f"\n  Reference: {name} - mean over {res['histotype'].nunique()} histotypes")
    say(summ.round(3).to_string())
    for rk in ("TMS", "E only", "C only (betweenness)"):
        sc = pooled.groupby("histotype")[RANKERS[rk]].rank(pct=True).values
        lo, hi = boot_ci(sc, pooled["y"].values.astype(int))
        say(f"  pooled {rk}: AUROC 95% CI {lo[0]:.3f}-{hi[0]:.3f}; AUPRC 95% CI {lo[1]:.3f}-{hi[1]:.3f}")
    return res

def section_E(allr, eff, lineage_of, mean_dep):
    say("\n" + "=" * 78 + f"\nE. LINEAGE SPECIFICITY (top {MAIN_CUTOFF}% genes; DepMap Chronos)\n" + "=" * 78)
    rows = []
    for h, md in mean_dep.items():
        kws = LINEAGE[h]
        other = eff.loc[~lineage_of.apply(lambda s: any(k in s for k in kws)).values].mean(axis=0)
        d = allr[allr["histotype"] == h]
        t_own = md.reindex(d[d["pct_rank"] <= MAIN_CUTOFF]["symbol"]).dropna()
        r_own = md.reindex(d[d["pct_rank"] > 50]["symbol"]).dropna()
        if len(t_own) < 10:
            continue
        rows.append({"histotype": h, "n_top_in_depmap": len(t_own),
                     "pct_top_essential_own": (t_own < DEP_THRESHOLD).mean() * 100,
                     "pct_lowerhalf_essential_own": (r_own < DEP_THRESHOLD).mean() * 100,
                     "median_effect_top_own": t_own.median(), "median_effect_top_other": other.reindex(t_own.index).median(),
                     "median_effect_lowerhalf_own": r_own.median()})
    if not rows:
        say("Not enough DepMap overlap for lineage test."); return
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "E_lineage_dependency.csv"), index=False)
    say(t.round(3).to_string(index=False))
    say(f"\nMean % essential in own lineage: top {MAIN_CUTOFF}% = {t['pct_top_essential_own'].mean():.1f}% vs "
        f"lower half = {t['pct_lowerhalf_essential_own'].mean():.1f}%")

def section_D_E(allr):
    say("\n" + "=" * 78 + "\nD. BENCHMARKS against reference gene sets\n" + "=" * 78)
    results = []
    df = find(DRIVER_GLOBS)
    if df:
        dr = pd.read_csv(df, sep="\t" if df.endswith(".tsv") else ",", dtype=str)
        col = next((c for c in dr.columns if c.lower() in ("gene symbol", "symbol", "gene", "hugo_symbol")), dr.columns[0])
        drivers = set(dr[col].dropna().str.strip())
        say(f"Driver list: {os.path.basename(df)} ({len(drivers)} genes, column '{col}')")
        results.append(benchmark(allr, {h: drivers for h in allr["histotype"].unique()}, "Cancer driver genes"))
    else:
        say(f"Driver list not found in {EXT} (e.g. cancer_gene_census.csv or Compendium_Cancer_Genes.tsv). Skipped.")
    ef, mf = find(DEPMAP_EFFECT_GLOB), find(DEPMAP_MODEL_GLOB)
    if ef and mf:
        say(f"DepMap: {os.path.basename(ef)} + {os.path.basename(mf)}")
        eff = pd.read_csv(ef, index_col=0); eff.columns = [c.split(" (")[0] for c in eff.columns]
        model = pd.read_csv(mf, dtype=str)
        model = model.set_index(next(c for c in ("ModelID", "DepMap_ID") if c in model.columns))
        lin_col = next((c for c in ("OncotreeLineage", "lineage", "Lineage") if c in model.columns), None)
        lineage_of = model[lin_col].reindex(eff.index).fillna("").str.lower()
        say("DepMap lineages: " + ", ".join(f"{k} ({v})" for k, v in lineage_of.value_counts().head(30).items()))
        dep_labels, mean_dep = {}, {}
        for h, kws in LINEAGE.items():
            m = lineage_of.apply(lambda s: any(k in s for k in kws))
            if m.sum() < 3:
                continue
            md = eff.loc[m.values].mean(axis=0); mean_dep[h] = md
            dep_labels[h] = set(md[md < DEP_THRESHOLD].index)
            say(f"  {h}: {int(m.sum())} cell lines, {len(dep_labels[h])} dependencies (mean Chronos < {DEP_THRESHOLD})")
        results.append(benchmark(allr, dep_labels, "DepMap lineage-matched dependencies"))
        section_E(allr, eff, lineage_of, mean_dep)
    else:
        say(f"DepMap files not found in {EXT} (need CRISPRGeneEffect.csv and Model.csv). Skipped D (DepMap) and E.")
    res = [r for r in results if r is not None and not r.empty]
    if res:
        res = pd.concat(res, ignore_index=True); res.to_csv(os.path.join(OUT, "D_benchmarks_per_histotype.csv"), index=False)
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            refs = res["reference"].unique()
            fig, axes = plt.subplots(1, len(refs), figsize=(4.2 * len(refs), 3.4), squeeze=False)
            for ax, ref in zip(axes[0], refs):
                s = res[res["reference"] == ref].groupby("ranker")["AUROC"].agg(["mean", "std"]).sort_values("mean")
                ax.barh(s.index, s["mean"], xerr=s["std"], color=["#2f6db5" if i == "TMS" else "#aab4bf" for i in s.index])
                ax.axvline(0.5, color="k", lw=0.6, ls="--"); ax.set_xlim(0.4, 1)
                ax.set_xlabel("AUROC (mean +/- SD across histotypes)"); ax.set_title(ref, fontsize=9)
            fig.tight_layout(); fig.savefig(os.path.join(OUT, "D_benchmarks.png"), dpi=300); plt.close(fig)
        except Exception as ex:
            say(f"(figure skipped: {ex})")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(EXT, exist_ok=True)
    say(f"ARBODHAM validation | main cut-off top {MAIN_CUTOFF}% | min histotypes {MIN_HISTO}")
    allr = load_scores()
    say(f"Scored histotypes: {allr['histotype'].nunique()} | scored gene rows: {len(allr):,}")
    section_A(allr); section_B(allr); section_C(allr); section_D_E(allr)
    open(os.path.join(OUT, "VALIDATION_REPORT.txt"), "w", encoding="utf-8").write("\n".join(REPORT))
    say(f"\nAll outputs in {OUT}")
