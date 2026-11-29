import os, glob, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
V, PC, EDG = os.path.join(B, "results", "validation"), os.path.join(B, "results", "per_cancer"), os.path.join(B, "results", "edges")
FIG = os.path.join(B, "results", "figures"); os.makedirs(FIG, exist_ok=True)
CUT, MIN_H = 2, int(os.environ.get("ARB_MINH", 3))
BLUE, ORANGE, GREEN, PINK, SKY, GRAY, DARK = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#B8BEC6", "#2B2F36"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300})
MM = 1 / 25.4
DONE, SKIPPED = [], []
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arb_style import palette, darken, lighten, legends_outside, check_overlaps, STYLE
plt.rcParams.update(STYLE)
FIG = os.path.join(FIG, "submission"); os.makedirs(FIG, exist_ok=True)
N_OVERLAP = []


def pal(key):
    globals().update(palette(key))


pal("Figure_1")


def f(name):
    p = os.path.join(V, name)
    return p if os.path.exists(p) else None


def csv(name, **kw):
    p = f(name)
    try:
        return pd.read_csv(p, **kw) if p else None
    except pd.errors.EmptyDataError:
        return None


def label(ax, s):
    ax.text(-0.18, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(fig, name):
    legends_outside(fig)
    if check_overlaps(fig, name):
        N_OVERLAP.append(name)
    for ext, kw in ((".pdf", {}), (".tif", {"dpi": 300})):
        out = os.path.join(FIG, name + ext)
        try:
            fig.savefig(out, bbox_inches="tight", **kw)
        except OSError:
            out = os.path.join(FIG, name + "_NEW" + ext); fig.savefig(out, bbox_inches="tight", **kw)
            print(f"   NOTE: {name}{ext} is open in another program, so this run saved {os.path.basename(out)}")
    plt.close(fig); DONE.append(name)


def panel(fn, ax, tag):
    try:
        fn(ax); label(ax, tag)
    except Exception as ex:
        ax.cla(); ax.axis("off"); ax.text(0.5, 0.5, f"panel {tag}: input missing", ha="center", va="center", color=GRAY, transform=ax.transAxes)
        SKIPPED.append(f"{tag}: {ex}")


def pretty(h):
    return h.replace("_region", "").replace("_", " ")


ranks = {}
for p in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
    d = pd.read_csv(p)
    if "scorable" in d and d.scorable.sum() > 0:
        d = d[d.scorable == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
        d["pct"] = (np.arange(len(d)) + 1) / len(d) * 100
        ranks[d.histotype.iloc[0]] = d
H = sorted(ranks)
qc = {}
for h in H:
    q = os.path.join(PC, f"{h}_QC.json")
    if os.path.exists(q):
        qc[h] = json.load(open(q))
rec = csv(f"recurrence_top{CUT}pct.csv", index_col=0)
prol = csv(f"B_hubs_top{CUT}pct_proliferation.csv", index_col=0)
ann = csv(f"F_G_hubs_top{CUT}pct_annotated.csv", index_col=0)

pal("Figure_2")
fig, axs = plt.subplots(1, 3, figsize=(178 * MM, 55 * MM), gridspec_kw={"wspace": 0.55})

def f2a(ax):
    A = csv("A_cutoff_comparison.csv")
    ax.plot(A.top_pct, A.multi_cancer_hubs, "-o", color=BLUE, lw=2, ms=4, label="Multi-cancer hubs")
    for k, (x, n, l) in enumerate(zip(A.top_pct, A.multi_cancer_hubs, A.lncRNA_hubs)):
        ax.annotate(f"{l} lncRNA", (x, n), textcoords="offset points", xytext=(5, -10) if k % 2 else (5, 6),
                    ha="left", fontsize=5.5, color=DARK)
    ax.set_ylim(0, A.multi_cancer_hubs.max() * 1.12)
    ax.axvline(CUT, color=ORANGE, lw=1, ls="--"); ax.text(CUT, ax.get_ylim()[1], " chosen", color=DARK, fontsize=6, va="top")
    ax.set_xlabel("Top % per histotype"); ax.set_ylabel("Hubs (prioritized in ≥3 histotypes)")

def f2b(ax):
    C = json.load(open(f("C_null_model.json")))
    ax.bar([0, 1], [C["null_mean"], C["observed"]], color=[GRAY, BLUE], width=0.6)
    ax.errorbar(0, C["null_mean"], yerr=[[0], [C["null_95"] - C["null_mean"]]], color=DARK, capsize=3, lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Permutation\nnull (95th pct)", "Observed"])
    ax.set_ylabel("Multi-cancer hubs"); p = C["p"]
    ax.set_title(f"{C['observed'] / C['null_mean']:.1f}× above chance, P = {p:.3f}", fontsize=7)

def f2c(ax):
    r = rec[rec.n_histotypes >= 1].n_histotypes.value_counts().sort_index()
    ax.bar(r.index, r.values, color=[BLUE if i >= MIN_H else GRAY for i in r.index], width=0.75)
    ax.set_yscale("log"); ax.set_xlabel("Cancers with the gene in top 2%"); ax.set_ylabel("Genes (log scale)")
    ax.axvline(MIN_H - 0.5, color=ORANGE, lw=1, ls="--")

for fn, ax, t in ((f2a, axs[0], "A"), (f2b, axs[1], "B"), (f2c, axs[2], "C")):
    panel(fn, ax, t)
save(fig, "Figure_2")

pal("Figure_3")
fig, axs = plt.subplots(1, 3, figsize=(178 * MM, 58 * MM), gridspec_kw={"wspace": 0.95, "width_ratios": [1.1, 1, 1]})

def f3a(ax):
    Hh = csv("H_weights_leave_one_cancer_out.csv")
    cols = {"TMS, CV weights": "AUPRC_cv_weights", "TMS, equal weights": "AUPRC_equal_weights",
            "Betweenness only": "AUPRC_C_only", "Degree only": "AUPRC_degree_only", "Expression only": "AUPRC_E_only",
            "Random (baseline)": "baseline"}
    m = {k: Hh[c].mean() for k, c in cols.items()}; se = {k: Hh[c].std() / np.sqrt(len(Hh)) for k, c in cols.items()}
    ks = list(cols)[::-1]; y = np.arange(len(ks))
    ax.barh(y, [m[k] for k in ks], xerr=[se[k] for k in ks], color=[BLUE if k.startswith("TMS") else GRAY for k in ks],
            height=0.65, error_kw={"lw": 0.7, "capsize": 2})
    ax.set_yticks(y); ax.set_yticklabels(ks); ax.set_xlabel("Held-out DepMap AUPRC (mean ± SE)")

def bench(ax, ref):
    D = csv("D_benchmarks_per_histotype.csv"); D = D[D.reference.str.contains(ref, case=False)]
    D = D.assign(ranker=D.ranker.replace({"C only (betweenness)": "Betweenness", "E only": "Expression (E)",
                                          "S only": "Significance (S)"}))
    s = D.groupby("ranker").AUROC.agg(["mean", "sem"]).sort_values("mean")
    y = np.arange(len(s))
    ax.barh(y, s["mean"] - 0.5, left=0.5, xerr=s["sem"], color=[BLUE if i == "TMS" else GRAY for i in s.index],
            height=0.65, error_kw={"lw": 0.7, "capsize": 2})
    ax.set_yticks(y); ax.set_yticklabels(s.index); ax.axvline(0.5, color=DARK, lw=0.6)
    ax.set_xlabel("AUROC (mean ± SE)")
    ax.set_title("Cancer driver genes" if "driver" in ref.lower() else "DepMap dependencies", fontsize=7)

panel(f3a, axs[0], "A"); panel(lambda ax: bench(ax, "driver"), axs[1], "B"); panel(lambda ax: bench(ax, "DepMap"), axs[2], "C")
save(fig, "Figure_3")

pal("Figure_4")
fig, axs = plt.subplots(1, 2, figsize=(178 * MM, 62 * MM), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.3]})

def f4a(ax):
    E = csv("E_lineage_dependency.csv").sort_values("pct_top_essential_own")
    y = np.arange(len(E))
    ax.hlines(y, E.pct_lowerhalf_essential_own, E.pct_top_essential_own, color=GRAY, lw=1)
    ax.plot(E.pct_lowerhalf_essential_own, y, "o", color=GRAY, ms=4, label="Lower half of ranking")
    ax.plot(E.pct_top_essential_own, y, "o", color=BLUE, ms=4, label=f"Top {CUT}%")
    ax.set_yticks(y); ax.set_yticklabels([pretty(h) for h in E.histotype])
    ax.set_xlabel("% essential in matched DepMap lineage"); ax.legend(frameon=False, loc="lower right")

def f4b(ax):
    I = csv("I_efficacy_vs_toxicity.csv")
    pick = lambda key: next(k for k in I.columns if key in k.lower())
    c = {"Lineage dependency": next(k for k in I.columns if "dep" in k.lower() and "selective" not in k.lower()),
         "Selective dependency": pick("selective"), "Pan-essential": pick("pan"), "Up in tumor (E > 1)": pick("up")}
    I = I.set_index("ranking"); I.index = [i.replace(" only", "").replace("Expression (E)", "Expression") for i in I.index]
    x = np.arange(len(c)); w = 0.8 / len(I)
    cols = [BLUE, SKY, ORANGE, PINK, GREEN, GRAY]
    for i, (name, row) in enumerate(I.iterrows()):
        ax.bar(x + i * w - 0.4 + w / 2, [row[v] for v in c.values()], width=w * 0.92, color=cols[i % len(cols)], label=name)
    nice = {"Lineage dependency": "Lineage\ndependency", "Selective dependency": "Selective\ndependency",
            "Pan-essential": "Pan-\nessential", "Up in tumor (E > 1)": "Up in tumor\n(E > 1)"}
    ax.set_xticks(x); ax.set_xticklabels([nice[k] for k in c]); ax.set_ylabel(f"% of each ranking's top {CUT}%")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))

panel(f4a, axs[0], "A"); panel(f4b, axs[1], "B"); save(fig, "Figure_4")

def f5(ax):
    r = rec[rec.n_histotypes >= MIN_H].copy()
    if prol is not None:
        r["prolif"] = prol.reindex(r.index).proliferation_linked
    top = pd.concat([r[r.prolif == 1].head(25), r[r.prolif != 1].head(35)]) if "prolif" in r else r.head(60)
    M = np.array([[1 if h in str(s).split(";") else 0 for h in H] for s in top.histotypes])
    cmap = matplotlib.colors.ListedColormap(["#F2F3F5", BLUE])
    ax.imshow(M, aspect="auto", cmap=cmap, interpolation="none")
    ax.set_xticks(range(len(H))); ax.set_xticklabels([pretty(h) for h in H], rotation=60, ha="right")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.symbol, fontsize=5)
    ax.set_xticks(np.arange(-0.5, len(H)), minor=True); ax.set_yticks(np.arange(-0.5, len(top)), minor=True)
    ax.grid(which="minor", color="white", lw=0.6); ax.tick_params(which="minor", length=0)
    if "prolif" in top:
        n1 = int((top.prolif == 1).sum())
        ax.axhline(n1 - 0.5, color=ORANGE, lw=1.2)
        ax.text(len(H) - 0.4, n1 / 2, "proliferation-\nlinked", fontsize=6, va="center")
        ax.text(len(H) - 0.4, n1 + (len(top) - n1) / 2, "not proliferation-\nlinked", fontsize=6, va="center")
    ax.set_title(f"Top multi-cancer hubs (filled = top {CUT}% in that histotype)", fontsize=7)

pal("Figure_5")
fig, ax = plt.subplots(figsize=(120 * MM, 175 * MM)); panel(f5, ax, ""); save(fig, "Figure_5")

pal("Figure_6")
fig, axs = plt.subplots(2, 2, figsize=(178 * MM, 130 * MM), gridspec_kw={"wspace": 0.45, "hspace": 0.95})

def f6a(ax):
    pr = csv("B_gene_proliferation_r.csv.gz")
    allr = pd.concat(ranks.values())[["histotype", "gene_id", "pct"]]
    pr = pr.merge(allr, on=["histotype", "gene_id"])
    bins = np.linspace(-1, 1, 61)
    ax.hist(pr.prolif_r.dropna(), bins=bins, density=True, color=GRAY, ec="white", lw=0.2, label="All scored genes")
    ax.hist(pr[pr.pct <= CUT].prolif_r.dropna(), bins=bins, density=True, color=BLUE, alpha=0.8, ec="white", lw=0.2, label=f"Top {CUT}%")
    ax.axvline(0.5, color=DARK, ls="--", lw=0.7); ax.set_xlabel("Spearman r with proliferation score"); ax.set_ylabel("Density")
    ax.legend(frameon=False)

def f6b(ax):
    a = ann.dropna(subset=["median_purity_r", "median_degree_retained"])
    c = np.where(a.median_purity_r <= -0.5, PINK, np.where(a.median_purity_r >= 0.5, ORANGE, BLUE))
    ax.scatter(a.median_purity_r, a.median_degree_retained.clip(upper=1.5), s=8, c=c, edgecolors="white", linewidths=0.4)
    ax.axvline(-0.5, color=GRAY, lw=0.6, ls="--"); ax.axvline(0.5, color=GRAY, lw=0.6, ls="--"); ax.axhline(0.5, color=GRAY, lw=0.6, ls="--")
    ax.set_xlabel("Median Spearman r with tumor purity"); ax.set_ylabel("Degree retained after\npurity adjustment")
    lo = min(-0.75, a.median_purity_r.min() - 0.05); ax.set_xlim(lo, max(0.55, a.median_purity_r.max() + 0.05)); ax.set_ylim(-0.15, 1.58)
    box = dict(fc="white", ec="none", pad=0.6)
    ax.text(lo + 0.03, 1.53, "microenvironment", color=darken(PINK), fontsize=6, ha="left", va="center", bbox=box)
    ax.text(0.05, 1.53, "purity-independent", color=darken(BLUE), fontsize=6, ha="center", va="center", bbox=box)

def f6c(ax):
    rows = []
    L3 = csv("L3_betweenness_seeds.csv")
    if L3 is not None:
        rows.append(("Betweenness seeds", L3.top2_retained_pct.median(), L3.top2_retained_pct.min(), L3.top2_retained_pct.max()))
    L2 = csv("L2_network_threshold.csv")
    if L2 is not None:
        for t, g in L2.groupby("threshold"):
            rows.append((f"|r| ≥ {t}", g.top2_retained_pct.median(), g.top2_retained_pct.min(), g.top2_retained_pct.max()))
    L1 = csv("L1_tcga_only_normals.csv")
    if L1 is not None:
        g = L1[L1.spearman_TMS < 0.999]
        rows.append(("TCGA-only normals", g.top2_retained_pct.median(), g.top2_retained_pct.min(), g.top2_retained_pct.max()))
    R = pd.DataFrame(rows, columns=["check", "med", "lo", "hi"]); y = np.arange(len(R))[::-1]
    ax.hlines(y, R.lo, R.hi, color=GRAY, lw=2); ax.plot(R.med, y, "o", color=BLUE, ms=5)
    ax.set_yticks(y); ax.set_yticklabels(R.check); ax.set_xlim(0, 102)
    ax.set_xlabel(f"% of top {CUT}% retained (median, range across histotypes)")

def f6d(ax):
    L1h = csv("L1_hubs_tcga_only.csv")
    orig = int(L1h.original.sum()); kept = int((L1h.original & L1h.tcga_only).sum())
    ax.bar([0], [orig], color=GRAY, width=0.6); ax.bar([1], [kept], color=BLUE, width=0.6)
    ax.text(1, kept, f"{100 * kept / orig:.0f}%", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Main analysis", "Retained with\nTCGA-only normals"])
    ax.set_ylabel("Multi-cancer hubs")

for fn, ax, t in ((f6a, axs[0, 0], "A"), (f6b, axs[0, 1], "B"), (f6c, axs[1, 0], "C"), (f6d, axs[1, 1], "D")):
    panel(fn, ax, t)
save(fig, "Figure_6")

pal("Figure_7")
fig = plt.figure(figsize=(178 * MM, 145 * MM)); gs = fig.add_gridspec(2, 2, wspace=0.45, hspace=0.5)

def f7a(ax):
    a = ann[ann.chrom == "chr8"]
    ax.scatter(a.start_mb, a.n_histotypes, s=10, color=[BLUE if m >= 116.7 else GRAY for m in a.start_mb], edgecolors="white", linewidths=0.4)
    ax.axvspan(116.7, 146, color=ORANGE, alpha=0.12, lw=0)
    lab = a[a.start_mb >= 139].sort_values("n_histotypes", ascending=False)
    import matplotlib.transforms as mtr
    tr = mtr.blended_transform_factory(ax.transData, ax.transAxes)
    for k, (_, r) in enumerate(lab.iterrows()):
        ty = 0.97 - k * 0.94 / max(len(lab) - 1, 1)
        ax.annotate(r.symbol, (r.start_mb, r.n_histotypes), xytext=(153, ty), textcoords=tr, fontsize=5.5, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.35, color=GRAY), annotation_clip=False)
    ax.set_xlim(0, 150)
    ax.set_xlabel("Chromosome 8 position (Mb, GRCh38)"); ax.set_ylabel("Histotypes prioritized"); ax.set_title("Hubs on chromosome 8 (8q24 shaded)", fontsize=7)

def f7b(ax):
    G = csv("G_8q24_copy_number.csv"); P = G.pivot_table(index="symbol", columns="histotype", values="spearman_expr_vs_cn")
    P = P.loc[P.median(axis=1).sort_values(ascending=False).index]
    im = ax.imshow(P.values, aspect="auto", cmap=CMAP, vmin=0, vmax=0.8)
    ax.set_yticks(range(len(P))); ax.set_yticklabels(P.index, fontsize=5.5)
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels([pretty(h) for h in P.columns], rotation=60, ha="right", fontsize=5.5)
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Spearman ρ, expression vs copy number", fontsize=6)

def f7c(ax):
    L4 = csv("L4_FAM83H_AS1_copy_number.csv").sort_values("rho_AS1_expr_vs_locus_CN")
    y = np.arange(len(L4))
    ax.barh(y, L4.rho_AS1_expr_vs_locus_CN, color=[BLUE if q < 0.05 else GRAY for q in L4.fdr], height=0.7)
    ax.set_yticks(y); ax.set_yticklabels([pretty(h) for h in L4.histotype]); ax.axvline(0, color=DARK, lw=0.6)
    ax.set_xlabel("ρ, FAM83H-AS1 expression vs locus copy number"); ax.set_title("Colored: FDR < 0.05", fontsize=7)

def gene_positions(ids):
    gtf = glob.glob(os.path.join(B, "raw_data", "gencode.v23*.gtf*")) + glob.glob(os.path.join(B, "external", "gencode.v23*.gtf*"))
    pos = {}
    if not gtf:
        return pos
    import gzip
    op = gzip.open if gtf[0].endswith(".gz") else open
    with op(gtf[0], "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f_ = line.split("\t", 9)
            if len(f_) > 8 and f_[2] == "gene":
                gid = f_[8].split('gene_id "', 1)[1].split('"', 1)[0]
                if gid in ids:
                    pos[gid] = (f_[0], int(f_[3]) / 1e6)
    return pos


def f7d(ax):
    import networkx as nx
    cnt, hs = {}, []
    for h, d in ranks.items():
        row = d[(d.symbol == "FAM83H-AS1") & (d.pct <= CUT)]
        f_ = os.path.join(EDG, f"{h}_edges.npz")
        if not len(row) or not os.path.exists(f_):
            continue
        gid = row.gene_id.iloc[0]
        z = np.load(f_, allow_pickle=True); g = np.asarray(z["genes"]).astype(str)
        w = np.where(g == gid)[0]
        if not len(w):
            continue
        hs.append(h); i = int(w[0]); m = (z["src"] == i) | (z["dst"] == i)
        for j in np.where(z["src"][m] == i, z["dst"][m], z["src"][m]):
            cnt[g[j]] = cnt.get(g[j], 0) + 1
    nb = sorted(cnt.items(), key=lambda kv: -kv[1])[:20]
    sym = pd.concat(ranks.values()).drop_duplicates("gene_id").set_index("gene_id").symbol.astype(str).to_dict()
    sym.update({g: "ZNF252P" for g in list(cnt) + list(sym) if str(sym.get(g, g)).startswith("ENSG00000196922")})
    pos8 = gene_positions(set(cnt))
    on8q24 = {gid for gid, (ch, mb) in pos8.items() if ch == "chr8" and mb >= 116.7}
    Gx = nx.Graph(); center = "FAM83H-AS1"
    for gid, n in nb:
        Gx.add_edge(center, gid, weight=n)
    ring = [g for g, _ in nb]; th = np.linspace(0, 2 * np.pi, len(ring), endpoint=False) + np.pi / 2 + np.pi / max(len(ring), 1)
    lay = {center: np.array([0.0, 0.0])}; lay.update({g: np.array([np.cos(t), np.sin(t)]) for g, t in zip(ring, th)})
    hubsym = set(ann.symbol) if ann is not None else set()
    nx.draw_networkx_edges(Gx, lay, ax=ax, width=[0.6 + 0.8 * w for _, _, w in Gx.edges(data="weight")], edge_color=GRAY)
    nx.draw_networkx_nodes(Gx, lay, ax=ax, node_size=[420 if n == center else 60 for n in Gx.nodes],
                           node_color=[ORANGE if n == center else (BLUE if n in on8q24 else GRAY) for n in Gx.nodes],
                           edgecolors=[DARK if (n != center and sym.get(n, n) in hubsym) else "white" for n in Gx.nodes], linewidths=0.8)
    ax.text(0, 0, "FAM83H-\nAS1", ha="center", va="center", fontsize=5, fontweight="bold", color=DARK)
    for g, t in zip(ring, th):
        deg = np.degrees(t) % 360; flip = 90 < deg < 270
        ax.text(1.14 * np.cos(t), 1.14 * np.sin(t), f"{sym.get(g, g)} ({cnt[g]})", fontsize=5, color=DARK,
                rotation=deg - 180 if flip else deg, rotation_mode="anchor", ha="right" if flip else "left", va="center")
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.45, 2.45); ax.set_aspect("equal")
    ax.set_title(f"FAM83H-AS1 co-expression partners\n(|r| ≥ 0.70; {len(hs)} cancers where it is top 2%)", fontsize=6.5)
    ax.text(0.5, -0.04, "colored = gene on 8q24; dark ring = multi-cancer hub\n(n) = cancers with this edge",
            transform=ax.transAxes, fontsize=5.5, color=DARK, ha="center", va="top")
    ax.axis("off")
    print("Fig 7D partners of FAM83H-AS1 (gene, n cancers, chromosome, Mb):")
    for gid, n in nb:
        ch, mb = pos8.get(gid, ("?", float("nan")))
        print(f"   {sym.get(gid, gid):<12} {n:>2}  {ch} {mb:.2f}")
    print(f"   on 8q24: {sum(g in on8q24 for g, _ in nb)} of {len(nb)}; cancers: {', '.join(hs)}")


for fn, sp, t in ((f7a, gs[0, 0], "A"), (f7b, gs[0, 1], "B"), (f7c, gs[1, 0], "C"), (f7d, gs[1, 1], "D")):
    panel(fn, fig.add_subplot(sp), t)
save(fig, "Figure_7")

pal("Figure_8")
fig, axs = plt.subplots(1, 3, figsize=(178 * MM, 62 * MM), gridspec_kw={"wspace": 0.8, "width_ratios": [1.2, 0.9, 1.1]})
def f8a(ax):
    J = csv("J_cox_meta_analysis.csv"); J = J[J.endpoint == "OS"].set_index("symbol")
    prot = J[(J.HR < 1) & (J.fdr < 0.05)].sort_values("fdr")
    print("Protective hubs at FDR < 0.05 (OS):", ", ".join(f"{s} (HR {r.HR:.2f})" for s, r in prot.head(12).iterrows()) or "none")
    focus = ["PLK1", "CDK1", "TPX2", "BUB1", "KIF11", "MODULE_8q24.3", "FAM83H", "FAM83H-AS1"] + prot.index[:2].tolist()
    J = J.reindex([s for s in focus if s in J.index])[::-1]; y = np.arange(len(J))
    ax.errorbar(J.HR, y, xerr=[J.HR - J.CI_low, J.CI_high - J.HR], fmt="none", ecolor=DARK, lw=0.8, capsize=2)
    ax.scatter(J.HR, y, s=22, marker="s", color=[BLUE if q < 0.05 else GRAY for q in J.fdr], zorder=3)
    ax.axvline(1, color=DARK, lw=0.6, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([s.replace("MODULE_8q24.3", "8q24.3 module") for s in J.index])
    ax.set_xlabel("Overall survival HR per SD\n(random-effects meta-analysis)"); ax.set_title("Colored: FDR < 0.05", fontsize=7)


def f8b(ax):
    K = csv("K_survival_vs_random_control.csv")
    order = ["hubs", "non-proliferation hubs", "random matched"]; x = np.arange(2); w = 0.26
    for i, (s, c) in enumerate(zip(order, [BLUE, SKY, GRAY])):
        v = [100 * (K[(K.set == s) & (K.endpoint == e)].fdr < 0.05).mean() for e in ("OS", "PFI")]
        ax.bar(x + (i - 1) * w, v, width=w * 0.92, color=c, label=s.capitalize())
    ax.set_xticks(x); ax.set_xticklabels(["Overall\nsurvival", "Progression-\nfree interval"]); ax.set_ylabel("% of genes prognostic (FDR < 0.05)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))

def f8c(ax):
    c = rec[rec.n_histotypes >= MIN_H].biotype.value_counts()
    lab = {"protein-coding": ("Protein-coding", "small molecule / antibody", BLUE), "lncRNA": ("lncRNA", "ASO / siRNA", ORANGE),
           "miRNA": ("miRNA", "mimic / antagomir", GREEN)}
    ks = [k for k in lab if k in c.index]; y = np.arange(len(ks))[::-1]
    ax.barh(y, [c[k] for k in ks], color=[lab[k][2] for k in ks], height=0.6)
    for yy, k in zip(y, ks):
        ax.text(c[k] + c.max() * 0.03, yy, f"{c[k]}\n{lab[k][1]}", va="center", fontsize=6)
    ax.set_yticks(y); ax.set_yticklabels([lab[k][0] for k in ks]); ax.set_xlim(0, c.max() * 1.9)
    ax.set_xlabel("Multi-cancer hubs"); ax.set_title("Biotype-aware routing", fontsize=7)


for fn, ax, t in ((f8a, axs[0], "A"), (f8b, axs[1], "B"), (f8c, axs[2], "C")):
    panel(fn, ax, t)
save(fig, "Figure_8")

def s3(ax):
    rows = []
    for p in (1, 2, 3, 5):
        r = csv(f"recurrence_top{p}pct.csv", index_col=0)
        if r is not None:
            rows.append((p, (r.n_histotypes >= MIN_H).sum()))
    R = pd.DataFrame(rows, columns=["pct", "hubs"])
    ax.bar(R.pct.astype(str) + "%", R.hubs, color=[BLUE if p == CUT else GRAY for p in R.pct], width=0.6)
    for i, v in enumerate(R.hubs):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=6.5)
    ax.set_xlabel("Top % per histotype"); ax.set_ylabel("Multi-cancer hubs")

def s4(ax):
    D = csv("D_benchmarks_per_histotype.csv"); D = D[D.reference.str.contains("DepMap")]
    P = D.pivot_table(index="histotype", columns="ranker", values="AUPRC")
    P = P.div(D.groupby("histotype").baseline_AUPRC.first(), axis=0)
    P = P.rename(columns={"C only (betweenness)": "Betweenness", "E only": "Expression (E)", "S only": "Significance (S)"})
    P = P[[c for c in ["TMS", "Betweenness", "Degree", "PageRank", "Significance (S)", "Expression (E)", "Random"] if c in P.columns]]
    im = ax.imshow(P.values, aspect="auto", cmap=CMAP)
    ax.set_yticks(range(len(P))); ax.set_yticklabels([pretty(h) for h in P.index])
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns, rotation=45, ha="right")
    for (a, b), v in np.ndenumerate(P.values):
        ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=5, color="white" if v > np.nanmax(P.values) * 0.6 else DARK)
    plt.colorbar(im, ax=ax, fraction=0.04).set_label("DepMap AUPRC / baseline", fontsize=6)

def s5(ax):
    q = pd.DataFrame(qc).T.dropna(subset=["median_log2fc_logscale"]).sort_values("median_log2fc_logscale")
    y = np.arange(len(q))
    ax.barh(y, q.median_log2fc_logscale.astype(float), color=BLUE, height=0.65)
    ax.set_yticks(y); ax.set_yticklabels([pretty(h) for h in q.index]); ax.axvline(0, color=DARK, lw=0.6)
    ax.set_xlabel("Median tumor − normal log2(TPM + 1) across genes")

def s6(ax):
    q = pd.DataFrame(qc).T
    x = q.spearman_degree_vs_expression.astype(float); y2 = pd.to_numeric(q.get("spearman_TMS_vs_expression"), errors="coerce")
    o = x.sort_values().index; yy = np.arange(len(o))
    ax.plot(x[o], yy, "o", color=GRAY, ms=4, label="Degree vs expression")
    ax.plot(y2[o], yy, "o", color=BLUE, ms=4, label="TMS vs expression")
    ax.set_yticks(yy); ax.set_yticklabels([pretty(h) for h in o]); ax.axvline(0, color=DARK, lw=0.6)
    ax.set_xlabel("Spearman ρ with mean tumor expression"); ax.legend(frameon=False)

def s8(ax):
    J = csv("J_cox_per_histotype.csv"); g = J[(J.symbol == "MODULE_8q24.3") & (J.endpoint == "OS")].sort_values("histotype")[::-1]
    y = np.arange(len(g)); lo, hi = np.exp(g.logHR_perSD - 1.96 * g.se), np.exp(g.logHR_perSD + 1.96 * g.se)
    ax.errorbar(g.HR_perSD, y, xerr=[g.HR_perSD - lo, hi - g.HR_perSD], fmt="s", color=BLUE, ms=3, capsize=2, lw=0.8)
    ax.axvline(1, color=DARK, lw=0.6, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([pretty(h) + ("" if s else " (age only)") for h, s in zip(g.histotype, g.stage_adjusted)])
    ax.set_xlabel("8q24.3 module, overall survival HR per SD")

def s9(ax):
    N = csv("N_geo_validation.csv"); y = np.arange(len(N))[::-1]; w = 0.27
    ax.barh(y + w, N.pct_top2_up, height=w, color=BLUE, label=f"TCGA top {CUT}% (matched cancer)")
    ax.barh(y, N.pct_hubs_up, height=w, color=SKY, label="Multi-cancer hubs")
    ax.barh(y - w, N.pct_background_up, height=w, color=GRAY, label="Other genes")
    ax.set_yticks(y); ax.set_yticklabels([f"{d}\n({t}, {a} N / {b} T)" for d, t, a, b in zip(N.dataset, N.tcga_histotype, N.n_normal, N.n_tumor)])
    ax.set_xlabel("% significantly higher in GEO tumors (FDR < 0.05)"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)

for key, name, fn, size in (("S4", "Supplementary_Fig_S4_cutoff", s3, (85, 60)), ("S7", "Supplementary_Fig_S7_DepMap_by_cancer", s4, (120, 110)),
                            ("S3", "Supplementary_Fig_S3_tumor_normal_QC", s5, (85, 85)), ("S5", "Supplementary_Fig_S5_expression_dependence", s6, (95, 85)),
                            ("S11", "Supplementary_Fig_S11_module_by_cancer", s8, (85, 85)), ("S14", "Supplementary_Fig_S14_GEO", s9, (120, 70))):
    pal(key); fig, ax = plt.subplots(figsize=(size[0] * MM, size[1] * MM)); panel(fn, ax, ""); save(fig, name)

try:
    sheets = {}
    sd = os.path.join(B, "results", "sample_design.csv")
    if os.path.exists(sd):
        sheets["S1_cohorts"] = pd.read_csv(sd)
    if qc:
        sheets["S2_networks_QC"] = pd.DataFrame(qc).T.reset_index(drop=True)
    sheets["S3_top2pct_per_histotype"] = pd.concat([d[d.pct <= CUT][["histotype", "gene_id", "symbol", "biotype", "E", "FDR",
                                                    "betweenness", "degree", "TMS_norm", "pct"]] for d in ranks.values()])
    if rec is not None:
        hubs = rec[rec.n_histotypes >= MIN_H].copy()
        for extra in (prol, ann):
            if extra is not None:
                hubs = hubs.join(extra[[c for c in extra.columns if c not in hubs.columns]])
        sheets["S4_multi_cancer_hubs"] = hubs.reset_index()
        sheets["S5_lncRNA_hubs"] = hubs[hubs.biotype != "protein-coding"].reset_index()
    for nm, fl in (("S6a_cox_meta", "J_cox_meta_analysis.csv"), ("S6b_survival_control", "K_survival_vs_random_control.csv"),
                   ("S7a_TCGA_only_normals", "L1_tcga_only_normals.csv"), ("S7b_network_threshold", "L2_network_threshold.csv"),
                   ("S7c_betweenness_seeds", "L3_betweenness_seeds.csv"), ("S7d_FAM83H_AS1_CN", "L4_FAM83H_AS1_copy_number.csv"),
                   ("S7e_mucosal_normals", "M_subsite_normals.csv"), ("S7f_GEO", "N_geo_validation.csv"), ("S7g_GEO_key_genes", "N_geo_key_genes.csv"),
                   ("S8a_benchmarks", "D_benchmarks_per_histotype.csv"), ("S8b_LOCO_weights", "H_weights_leave_one_cancer_out.csv"),
                   ("S8c_efficacy_toxicity", "I_efficacy_vs_toxicity.csv"), ("S8d_lineage", "E_lineage_dependency.csv"),
                   ("S8e_8q24_CN", "G_8q24_copy_number.csv")):
        d = csv(fl)
        if d is not None:
            sheets[nm] = d
    with pd.ExcelWriter(os.path.join(FIG, "Supplementary_Tables.xlsx")) as xw:
        REN = {"S4": "S5", "S5": "S7", "S6": "S8", "S7": "S6", "S8": "S4"}
        new = {}
        for nm, d in sheets.items():
            k = nm.split("_")[0]; num = k.rstrip("abcdefg"); new[REN.get(num, num) + k[len(num):] + nm[len(k):]] = d
        for nm in sorted(new, key=lambda n: (int(n.split("_")[0].rstrip("abcdefg")[1:]), n)):
            new[nm].to_excel(xw, sheet_name=nm[:31], index=False)
    DONE.append(f"Supplementary_Tables.xlsx ({len(sheets)} sheets)")
except Exception as ex:
    SKIPPED.append(f"tables: {ex}")

print("Made:", ", ".join(DONE))
print("Skipped panels:" if SKIPPED else "No panels skipped.")
for s in SKIPPED:
    print("  ", s)
print("Figures with possible overlaps:", ", ".join(N_OVERLAP) if N_OVERLAP else "none")
print("Output folder:", FIG)

