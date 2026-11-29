import os, re, glob, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from scipy import stats
warnings.filterwarnings("ignore")

B = os.environ.get("ARB_BASE", r"D:\ARBODHAM_REBUILD")
V, PC, WORK = os.path.join(B, "results", "validation"), os.path.join(B, "results", "per_cancer"), os.path.join(B, "work")
FIG = os.path.join(B, "results", "figures"); os.makedirs(FIG, exist_ok=True)
CUT, MIN_H = 2, int(os.environ.get("ARB_MINH", 3))
MODULE = os.environ.get("ARB_MODULE", "FAM83H,FAM83H-AS1,EXOSC4,SHARPIN,SLC52A2,BOP1,HGH1,PYCRL,TONSL,RECQL4,ARHGAP39").split(",")
BLUE, ORANGE, GREEN, PINK, SKY, GRAY, DARK, LIGHT = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#B8BEC6", "#2B2F36", "#EEF1F4"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
                     "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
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


def csv(name, **kw):
    p = os.path.join(V, name)
    try:
        return pd.read_csv(p, **kw) if os.path.exists(p) else None
    except pd.errors.EmptyDataError:
        return None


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


def label(ax, s, x=-0.16):
    if s:
        ax.text(x, 1.05, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def panel(fn, ax, tag=""):
    try:
        fn(ax); label(ax, tag)
    except Exception as ex:
        ax.cla(); ax.axis("off"); ax.text(0.5, 0.5, f"panel {tag}: input missing", ha="center", color=GRAY, transform=ax.transAxes)
        SKIPPED.append(f"{tag or fn.__name__}: {ex}")


def sci(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10$^{{{int(e)}}}$"


def pretty(h):
    return h.replace("_region", "").replace("_", " ")


def box(ax, x, y, w, h, title, body="", fc=LIGHT, ec=DARK, tc=DARK, fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec=ec, lw=0.7))
    fig = ax.figure; r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    for k in range(14):
        f = fs - 0.3 * k
        t1 = ax.annotate(title, (x + w / 2, y + h), xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                         fontsize=f + 0.5, fontweight="bold", color=tc)
        t2 = ax.annotate(body, (x + w / 2, y + h), xytext=(0, -5 - 1.5 * (f + 0.5)), textcoords="offset points", ha="center",
                         va="top", fontsize=f - 0.5, color=tc, linespacing=1.3) if body else None
        ext = [t.get_window_extent(r) for t in (t1, t2) if t is not None]
        lo = inv.transform((0, min(e.y0 for e in ext)))[1]
        wide = max(inv.transform((e.x1, 0))[0] - inv.transform((e.x0, 0))[0] for e in ext)
        if (lo >= y + 0.008 and wide <= w - 0.01) or f <= 4.3:
            return
        t1.remove()
        if t2 is not None:
            t2.remove()


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK, shrinkA=0, shrinkB=0))


ranks = {}
for p in sorted(glob.glob(os.path.join(PC, "*_TMS.csv"))):
    d = pd.read_csv(p)
    if "scorable" in d and d.scorable.sum() > 0:
        d = d[d.scorable == 1].sort_values("TMS_norm", ascending=False).reset_index(drop=True)
        d["pct"] = (np.arange(len(d)) + 1) / len(d) * 100
        for c, src in (("E_r", "E"), ("S_r", "S"), ("C_r", "betweenness")):
            if c not in d:
                d[c] = d[src].rank(pct=True)
        ranks[d.histotype.iloc[0]] = d
H = sorted(ranks)
rec = csv(f"recurrence_top{CUT}pct.csv", index_col=0)
hubs = rec[rec.n_histotypes >= MIN_H] if rec is not None else None
hub_ids = set(hubs.index) if hubs is not None else set()
prol = csv(f"B_hubs_top{CUT}pct_proliferation.csv", index_col=0)
sd_path = os.path.join(B, "results", "sample_design.csv")
SD = pd.read_csv(sd_path) if os.path.exists(sd_path) else None
n_tum = int(SD.tumor.sum()) if SD is not None else 7491
n_nt = int(SD.normal_tcga.sum()) if SD is not None else 617
n_ng = int(SD.normal_gtex.sum()) if SD is not None else 3426
n_hubs = len(hub_ids) or 687
n_lnc = int((hubs.biotype == "lncRNA").sum()) if hubs is not None else 19


def workflow(ax):
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.07, 1.01); ax.axis("off")
    box(ax, 0.00, 0.64, 0.22, 0.34, "Input data", f"TCGA tumors ({n_tum:,})\nTCGA normals ({n_nt})\nGTEx normals ({n_ng:,})\nUCSC Toil, GENCODE v23", fc=FACE1)
    box(ax, 0.265, 0.78, 0.235, 0.21, "Tumor vs. matched normal", "Welch t-test, BH-FDR\nE = log2 fold change\nS = −log10 FDR", fc=FACE1, fs=5.8)
    box(ax, 0.265, 0.535, 0.235, 0.21, "Tumor co-expression network", "Pearson |r| ≥ 0.70\nblock-wise, per cancer\nC = betweenness", fc=FACE1, fs=5.8)
    box(ax, 0.54, 0.58, 0.20, 0.40, "Triple Metric Score", "rank E, S, C within\neach cancer (percentile)\n\nTMS = mean of ranks\n(equal weights,\nfixed in advance)", fc=FACE2, ec=ORANGE)
    box(ax, 0.79, 0.66, 0.21, 0.32, "Prioritization", f"top 2% per cancer\n(17 scored cancers)\n\n{n_hubs} multi-cancer hubs\n(≥ 3 cancers)", fc=FACE2, ec=ORANGE)
    arrow(ax, 0.22, 0.86, 0.27, 0.88); arrow(ax, 0.22, 0.74, 0.27, 0.65)
    arrow(ax, 0.49, 0.88, 0.54, 0.82); arrow(ax, 0.49, 0.64, 0.54, 0.72); arrow(ax, 0.74, 0.80, 0.79, 0.82)
    ax.text(0.5, 0.475, "Independent validation (nothing below enters the score)", ha="center", fontsize=7, fontweight="bold", color=DARK)
    vals = [("Function", "OncoKB drivers\nDepMap 24Q4\ndependencies"), ("Specificity", "tumor-upregulated\nvs. pan-essential\n(toxicity)"),
            ("Confounders", "proliferation\ntumor purity\ncopy number"), ("Clinic", "OS / PFI Cox\nmeta-analysis vs.\nmatched random genes"),
            ("Replication", "3 GEO cohorts\nrobustness: seeds,\nthresholds, normals")]
    for k, (t, b) in enumerate(vals):
        box(ax, 0.005 + k * 0.2, 0.19, 0.185, 0.25, t, b, fc="white", ec=BLUE)
    arrow(ax, 0.895, 0.66, 0.895, 0.50)
    box(ax, 0.10, -0.05, 0.36, 0.16, "Protein-coding hubs", "small molecules / antibodies\n(e.g., KIF11, PLK1, CDK1)", fc=FACE1, ec=BLUE, fs=6.2)
    box(ax, 0.54, -0.05, 0.36, 0.16, f"lncRNA hubs ({n_lnc})", "ASO / siRNA\n(e.g., FAM83H-AS1, 8q24.3)", fc=FACE2, ec=ORANGE, fs=6.2)
    ax.text(0.5, 0.118, "Biotype-aware therapeutic routing", va="bottom", ha="center", fontsize=7, fontweight="bold", color=DARK)


def cohort(ax):
    sd = SD[SD.tumor > 0].sort_values("tumor"); y = np.arange(len(sd))
    ax.barh(y, sd.tumor, color=BLUE, height=0.7, label="TCGA tumors")
    ax.barh(y, -sd.normal_tcga, color=SKY, height=0.7, label="TCGA normals")
    ax.barh(y, -(sd.normal_tcga + sd.normal_gtex), left=0, color=GRAY, height=0.7, label="GTEx normals", zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([pretty(h) + ("" if (a + b) >= 5 else " *") for h, a, b in zip(sd.histotype, sd.normal_tcga, sd.normal_gtex)])
    ax.axvline(0, color=DARK, lw=0.6); xt = ax.get_xticks(); ax.set_xticks(xt); ax.set_xticklabels([f"{abs(int(v))}" for v in xt])
    ax.set_xlabel("Samples (normals left, tumors right)"); ax.legend(frameon=False, loc="lower right")
    ax.text(0.0, -0.27, "* no matched normal tissue: network only, not scored", transform=ax.transAxes, fontsize=6, color=DARK)


def biotypes(ax):
    allg = pd.concat(ranks.values()); top = allg[allg.pct <= CUT]
    cats = [c for c in ["protein-coding", "lncRNA", "miRNA"] if (allg.biotype == c).any()]
    rows = [("All scored genes", allg), (f"Top {CUT}% per cancer", top)]
    if hubs is not None:
        rows.append(("Multi-cancer hubs", hubs))
    for i, (lab, df) in enumerate(rows):
        frac = df.biotype.value_counts(normalize=True).reindex(cats).fillna(0) * 100; left = 0
        for c, col in zip(cats, [{"protein-coding": BLUE, "lncRNA": ORANGE, "miRNA": GREEN}[x] for x in cats]):
            ax.barh(i, frac[c], left=left, color=col, height=0.6, edgecolor="white", lw=0.8, label=c if i == 0 else None)
            if frac[c] >= 7:
                ax.text(left + frac[c] / 2, i, f"{frac[c]:.0f}%", ha="center", va="center", fontsize=6, color=DARK)
            left += frac[c]
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("% of genes by biotype"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))


fig = plt.figure(figsize=(178 * MM, 160 * MM)); gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.3, wspace=0.55)
a = fig.add_subplot(gs[0, :]); panel(workflow, a, "A")
panel(cohort, fig.add_subplot(gs[1, 0]), "B")
panel(biotypes, fig.add_subplot(gs[1, 1]), "C")
save(fig, "Figure_1")


def s1(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [("Phase I  Data ingestion", "Toil log2(TPM+0.001) → TPM → log2(TPM+1)\nGENCODE v23 biotypes; small/structural RNAs removed\nfilter: mean tumor log2(TPM+1) > τ (0.08 / 0.15)"),
             ("Phase II  Network reconstruction", "tumor samples only; Pearson r in 400-gene blocks\nedge if |r| ≥ 0.70 (weight |r|)\ndegree, PageRank, eigenvector, betweenness (k = 500, seed 42)"),
             ("Phase III  Triple Metric Score", "E = log2[(μT + 0.001)/(μN + 0.001)];  S = −log10(FDR);  C = betweenness\nE_r, S_r, C_r = within-cancer percentile ranks\nTMS_norm = (TMS_raw - min) / (max - min + 10⁻⁴),  TMS_raw = (E_r + S_r + C_r)/3"),
             ("Phase IV  Prioritization and routing", "top 2% per cancer; hub = top 2% in ≥ 3 of 17 cancers\nprotein-coding → small molecule / antibody;  lncRNA → ASO / siRNA;  miRNA → mimic / antagomir"),
             ("Phase V  Validation", "permutation null; OncoKB; DepMap 24Q4 (lineage, pan-essential); leave-one-cancer-out weights\nproliferation; ABSOLUTE purity; GISTIC2; Cox OS/PFI meta-analysis vs. matched random genes\nGEO GSE42568, GSE15852, GSE31210; seeds, thresholds, TCGA-only and mucosal normals")]
    for k, (t, b) in enumerate(steps):
        y = 0.82 - k * 0.2
        box(ax, 0.02, y, 0.96, 0.16, t, b, fc=FACE2 if k == 2 else LIGHT, ec=ORANGE if k == 2 else DARK, fs=6.6)
        if k < len(steps) - 1:
            arrow(ax, 0.5, y, 0.5, y - 0.04)


pal("S1"); fig, ax = plt.subplots(figsize=(178 * MM, 150 * MM)); panel(s1, ax); save(fig, "Supplementary_Fig_S1_workflow")


def s2(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.32, 0.80, 0.36, 0.15, "Prioritized gene", "top 2% TMS in its cancer", fc=LIGHT)
    box(ax, 0.32, 0.55, 0.36, 0.15, "GENCODE v23 biotype?", "", fc="white")
    arrow(ax, 0.5, 0.80, 0.5, 0.70)
    out = [("protein-coding", "Protein-directed", "small molecule, antibody,\nPROTAC; check pan-essential\n(DepMap) for toxicity", BLUE, FACE1),
           ("lncRNA", "RNA-directed", "antisense oligonucleotide\n(gapmer), siRNA; check copy\nnumber and network partners", ORANGE, FACE2),
           ("miRNA", "RNA-directed", "mimic (if down) or\nantagomir (if up)", GREEN, FACE3)]
    for k, (bt, t, b, ec, fc) in enumerate(out):
        x = 0.02 + k * 0.33
        arrow(ax, 0.5, 0.55, x + 0.145, 0.50)
        ax.text(x + 0.145, 0.445, bt, fontsize=6.5, color=darken(ec), fontweight="bold", ha="center", va="bottom")
        box(ax, x, 0.12, 0.29, 0.30, t, b, fc=fc, ec=ec)


pal("S2"); fig, ax = plt.subplots(figsize=(130 * MM, 85 * MM)); panel(s2, ax); save(fig, "Supplementary_Fig_S2_routing")


def s7a(ax):
    F = csv("F_purity_top_genes.csv"); order = F.groupby("histotype").purity_r.median().sort_values().index
    data = [F[F.histotype == h].purity_r.dropna() for h in order]
    bp = ax.boxplot(data, vert=False, widths=0.6, showfliers=False, patch_artist=True)
    for k, b in enumerate(bp["boxes"]):
        b.set(facecolor=ORANGE if order[k] == "Kidney" else SKY, edgecolor=DARK, lw=0.6)
    for el in ("whiskers", "caps", "medians"):
        plt.setp(bp[el], color=DARK, lw=0.6)
    ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels([pretty(h) for h in order])
    ax.axvline(0, color=DARK, lw=0.5); ax.set_xlabel("Spearman r with tumor purity (top-2% genes)")


def s7b(ax):
    F = csv("F_purity_top_genes.csv"); g = F.groupby("histotype").degree_retained.median().sort_values()
    ax.barh(range(len(g)), g.values, color=[ORANGE if h == "Kidney" else BLUE for h in g.index], height=0.65)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([pretty(h) for h in g.index]); ax.axvline(0.5, color=DARK, lw=0.6, ls="--")
    ax.set_xlabel("Median degree retained after\npurity adjustment")


pal("S8"); fig, axs = plt.subplots(1, 2, figsize=(178 * MM, 75 * MM), gridspec_kw={"wspace": 0.6})
panel(s7a, axs[0], "A"); panel(s7b, axs[1], "B"); save(fig, "Supplementary_Fig_S8_purity")


def landscape(ax, h):
    d = ranks[h]; top = d.pct <= CUT; hub = d.gene_id.isin(hub_ids) & top
    ax.scatter(d.E_r[~top], d.C_r[~top], s=1.5, color=GRAY, alpha=0.35, lw=0, rasterized=True)
    ax.scatter(d.E_r[top & ~hub], d.C_r[top & ~hub], s=5, color=SKY, lw=0, label=f"top {CUT}%")
    ax.scatter(d.E_r[hub], d.C_r[hub], s=7, color=BLUE, lw=0, label="multi-cancer hub")
    lnc = top & (d.biotype == "lncRNA")
    ax.scatter(d.E_r[lnc], d.C_r[lnc], s=16, facecolor="none", edgecolor=ORANGE, lw=0.8, label="lncRNA (top 2%)")
    for k, s in enumerate(("KIF11", "FAM83H-AS1")):
        r = d[(d.symbol == s) & top]
        if len(r):
            ax.annotate(s, (r.E_r.iloc[0], r.C_r.iloc[0]), fontsize=5.5, xytext=(0.06, 0.93 - 0.12 * k), textcoords="axes fraction",
                        bbox=dict(fc="white", ec="none", pad=0.4), arrowprops=dict(arrowstyle="-", lw=0.4, color=DARK, shrinkA=0, shrinkB=2))
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_title(pretty(h), fontsize=7)
    ax.set_xlabel("Expression-change rank (E_r)"); ax.set_ylabel("Centrality rank (C_r)")


pal("S6")
sel = [h for h in ("Breast", "Lung", "Ovary", "Kidney") if h in ranks] or H[:4]
fig, axs = plt.subplots(1, len(sel), figsize=(178 * MM, 50 * MM), gridspec_kw={"wspace": 0.4}, squeeze=False)
for k, h in enumerate(sel):
    panel(lambda ax, h=h: landscape(ax, h), axs[0, k], "ABCD"[k])
axs[0, 0].legend(frameon=False, loc="lower left", fontsize=5.5, markerscale=1.5)
fig.text(0.5, -0.30, "Horizontal band: genes with zero betweenness share one tied centrality rank.", ha="center", fontsize=6)
save(fig, "Supplementary_Fig_S6_TMS_landscape")


def s11a(ax):
    J = csv("J_cox_meta_analysis.csv"); J = J[(J.endpoint == "OS") & (J.symbol != "MODULE_8q24.3")].copy()
    fdr = J.fdr if "fdr" in J else J.p
    J["lhr"], J["y"] = np.log(J.HR), -np.log10(fdr.clip(lower=1e-300))
    plist = set(prol[prol.proliferation_linked == 1].symbol) if prol is not None else set()
    c = [BLUE if s in plist else ORANGE for s in J.symbol]
    ax.scatter(J.lhr, J.y, s=5, c=c, lw=0, alpha=0.8)
    ax.axhline(-np.log10(0.05), color=DARK, lw=0.5, ls="--"); ax.axvline(0, color=DARK, lw=0.5)
    offs = {"PLK1": (14, 10), "CDK1": (16, -2), "TPX2": (16, -14), "KIF11": (-30, 16), "FAM83H": (14, -12),
            "TIGIT": (10, 12), "CD2": (-6, -18), "CXCL10": (14, -12)}
    for s, o in offs.items():
        r = J[J.symbol == s]
        if len(r):
            ax.annotate(s, (r.lhr.iloc[0], r.y.iloc[0]), fontsize=5.5, xytext=o, textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=DARK, shrinkA=0, shrinkB=1), annotation_clip=False)
    ymax = J.y.max(); n_top = int(np.isclose(J.y, ymax).sum())
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    if n_top >= 5 and ymax > 2:
        ax.text(0.99, 1.0, f"{n_top} genes at FDR floor (−log10 = {ymax:.1f})", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color=DARK)
    ax.set_xlabel("ln hazard ratio per SD (overall survival)"); ax.set_ylabel("−log10 meta-analysis FDR")
    ax.scatter([], [], s=12, color=BLUE, label="proliferation-linked"); ax.scatter([], [], s=12, color=ORANGE, label="other programs")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2, borderaxespad=0.1)
    ax.set_xlim(J.lhr.min() - 0.06, J.lhr.max() + 0.08)
    x0 = ax.get_xlim()[0]; ax.set_xlim(min(x0, -0.25), ax.get_xlim()[1])


def s11b(ax):
    K = csv("K_survival_vs_random_control.csv"); K = K[K.endpoint == "OS"]
    for s, c in (("hubs", BLUE), ("non-proliferation hubs", SKY), ("random matched", GRAY)):
        v = np.sort(K[K.set == s].logHR.abs().values)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.6, label=f"{s.capitalize()} (n = {len(v)})")
    p = stats.mannwhitneyu(K[K.set == "hubs"].logHR.abs(), K[K.set == "random matched"].logHR.abs(), alternative="greater").pvalue
    ax.set_xlabel("|ln hazard ratio| per SD (overall survival)"); ax.set_ylabel("Cumulative fraction of genes")
    ax.legend(frameon=False, loc="lower right"); ax.set_title(f"Hubs vs. random: Mann–Whitney P = {sci(p)}", fontsize=7)


pal("S12"); fig, axs = plt.subplots(1, 2, figsize=(178 * MM, 70 * MM), gridspec_kw={"wspace": 0.35})
panel(s11a, axs[0], "A"); panel(s11b, axs[1], "B"); save(fig, "Supplementary_Fig_S12_hub_survival")


def km(t, e):
    o = np.argsort(t); t, e = t[o], e[o]; ut = np.unique(t[e == 1]); s, xs, ys = 1.0, [0], [1.0]
    for u in ut:
        n = (t >= u).sum(); dth = ((t == u) & (e == 1)).sum(); s *= 1 - dth / n; xs += [u, u]; ys += [ys[-1], s]
    return np.array(xs), np.array(ys)


def logrank(groups):
    O = E = Var = 0.0
    for t, e, g in groups:
        for u in np.unique(t[e == 1]):
            at = t >= u; n, n1 = at.sum(), (at & g).sum(); dd = ((t == u) & (e == 1)).sum(); d1 = ((t == u) & (e == 1) & g).sum()
            O += d1; E += dd * n1 / n
            if n > 1:
                Var += dd * (n1 / n) * (1 - n1 / n) * (n - dd) / (n - 1)
    chi = (O - E) ** 2 / Var if Var > 0 else 0
    return stats.chi2.sf(chi, 1)


KM_DATA = {}
try:
    surv = (glob.glob(os.path.join(B, "raw_data", "Survival_SupplementalTable_S1*")) + glob.glob(os.path.join(B, "external", "Survival_SupplementalTable_S1*")))[0]
    sv = pd.read_csv(surv, sep="\t"); sid = next(c for c in ("sample", "Sample") if c in sv.columns)
    sv["sid"] = sv[sid].astype(str).str[:15]; sv = sv.drop_duplicates("sid").set_index("sid")
    design = json.load(open(os.path.join(WORK, "design.json")))
    genes = pd.read_csv(os.path.join(WORK, "gene_order.csv"))["gene_id"].values; gpos = pd.Series(np.arange(len(genes)), index=genes)
    ann = pd.read_csv(os.path.join(WORK, "gene_annotation.csv"), index_col=0)
    mod_ids = [i for i in ann.index[ann.symbol.isin(MODULE)] if i in gpos.index]
    for h in H:
        X = np.load(os.path.join(WORK, "tumor", f"{h}.npy"), mmap_mode="r")
        Z = np.asarray(X[gpos[mod_ids].values, :], float)
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-9); score = Z.mean(0)
        S = sv.reindex([t[:15] for t in design[h]["tumor"]])
        t = pd.to_numeric(S["OS.time"], errors="coerce").values / 365.25; e = pd.to_numeric(S["OS"], errors="coerce").values
        ok = np.isfinite(t) & np.isfinite(e) & np.isfinite(score)
        if ok.sum() >= 30 and e[ok].sum() >= 10:
            sc = score[ok]; hi, lo = sc >= np.quantile(sc, 2 / 3), sc <= np.quantile(sc, 1 / 3)
            KM_DATA[h] = (t[ok], e[ok].astype(int), hi, lo)
except Exception as ex:
    SKIPPED.append(f"KM data: {ex}")


def km_panel(ax, hs, title):
    strata = []
    for grp, c in (("hi", ORANGE), ("lo", BLUE)):
        T = np.concatenate([KM_DATA[h][0][KM_DATA[h][2] if grp == "hi" else KM_DATA[h][3]] for h in hs])
        Ev = np.concatenate([KM_DATA[h][1][KM_DATA[h][2] if grp == "hi" else KM_DATA[h][3]] for h in hs])
        x, y = km(T, Ev); ax.step(x, y, where="post", color=c, lw=1.4)
        ax.text(9.8, 0.06 if grp == "lo" else 0.16, f"n = {len(T)}", color=darken(c), ha="right", fontsize=5.5)
    for h in hs:
        t, e, hi, lo = KM_DATA[h]; m = hi | lo; strata.append((t[m], e[m], hi[m]))
    p = logrank(strata)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.02); ax.set_xlabel("Years"); ax.set_xticks([0, 5, 10])
    ax.set_title(f"{title}\n{'stratified ' if len(hs) > 1 else ''}log-rank P = {sci(p)}", fontsize=6.5, pad=4)
    print(f"S13 KM {title}: P = {p:.2e}, n high = {sum(len(KM_DATA[h][0][KM_DATA[h][2]]) for h in hs)}")


if KM_DATA:
    pal("S13")
    J = csv("J_cox_per_histotype.csv")
    best = []
    if J is not None:
        g = J[(J.symbol == "MODULE_8q24.3") & (J.endpoint == "OS") & J.histotype.isin(KM_DATA)].sort_values("p")
        best = g.histotype.head(4).tolist()
    best = best or list(KM_DATA)[:4]
    fig, axs = plt.subplots(1, 1 + len(best), figsize=(178 * MM, 58 * MM), gridspec_kw={"wspace": 0.3}, squeeze=False, sharey=True)
    panel(lambda ax: km_panel(ax, list(KM_DATA), f"All {len(KM_DATA)} cancers"), axs[0, 0], "")
    axs[0, 0].set_ylabel("Overall survival probability")
    for k, h in enumerate(best):
        panel(lambda ax, h=h: km_panel(ax, [h], pretty(h)), axs[0, k + 1], "")
    for k, ax in enumerate(axs[0]):
        ax.text(-0.08 if k else -0.32, 1.30, "ABCDE"[k], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.legend([plt.Line2D([], [], color=c, lw=1.4) for c in (ORANGE, BLUE)], ["High 8q24.3 module score (top third)", "Low 8q24.3 module score (bottom third)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=6.5)
    save(fig, "Supplementary_Fig_S13_module_KM")
else:
    SKIPPED.append("S13 KM: survival data or module genes not found")


def s13a(ax):
    L1 = csv("L1_tcga_only_normals.csv").sort_values("top2_retained_pct"); M = csv("M_subsite_normals.csv")
    y = np.arange(len(L1))
    ax.barh(y, L1.top2_retained_pct, color=[GRAY if r > 0.999 else BLUE for r in L1.spearman_TMS], height=0.65, label="TCGA-only normals")
    if M is not None:
        for _, r in M.iterrows():
            if r.histotype in set(L1.histotype):
                yy = list(L1.histotype).index(r.histotype)
                ax.plot(r.top2_shared_with_original_pct, yy, "D", color=ORANGE, ms=4, label="mucosal GTEx only" if _ == 0 else None)
    ax.set_yticks(y); ax.set_yticklabels([pretty(h) + (" (control)" if r > 0.999 else "") for h, r in zip(L1.histotype, L1.spearman_TMS)])
    ax.set_xlim(0, 102); ax.set_xlabel(f"% of top {CUT}% retained vs. main analysis")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)


def s13b(ax):
    L2, L3 = csv("L2_network_threshold.csv"), csv("L3_betweenness_seeds.csv")
    xs = {0.65: 0, 0.75: 2}
    for _, r in L2.iterrows():
        ax.plot(xs[r.threshold] + np.random.default_rng(len(r.histotype)).uniform(-0.15, 0.15), r.top2_retained_pct, "o", color=BLUE, ms=4)
    if L3 is not None:
        for _, r in L3.iterrows():
            ax.plot(1 + np.random.default_rng(len(r.histotype) + r.seed).uniform(-0.15, 0.15), r.top2_retained_pct, "s", color=ORANGE, ms=4)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["|r| ≥ 0.65", "betweenness\nnew seeds", "|r| ≥ 0.75"])
    ax.set_ylim(50, 101); ax.set_ylabel(f"% of top {CUT}% retained"); ax.axhline(100, color=GRAY, lw=0.5)
    ax.set_xlim(-0.5, 2.5)
    ax.plot([], [], "o", color=BLUE, ms=4, label="Co-expression threshold (vs |r| ≥ 0.70)")
    ax.plot([], [], "s", color=ORANGE, ms=4, label="New betweenness seeds (vs seed 42)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)


pal("S9"); fig, axs = plt.subplots(1, 2, figsize=(178 * MM, 70 * MM), gridspec_kw={"wspace": 0.55, "width_ratios": [1.3, 1]})
panel(s13a, axs[0], "A"); panel(s13b, axs[1], "B"); save(fig, "Supplementary_Fig_S9_robustness")


def s14(ax):
    K = csv("N_geo_key_genes.csv"); P = K.pivot(index="symbol", columns="dataset", values="log2FC"); Q = K.pivot(index="symbol", columns="dataset", values="fdr")
    P = P.loc[P.mean(axis=1).sort_values(ascending=False).index]; Q = Q.reindex_like(P)
    v = np.nanmax(np.abs(P.values)); im = ax.imshow(P.values, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    for (i, j), val in np.ndenumerate(P.values):
        if np.isnan(val):
            ax.text(j, i, "n.m.", ha="center", va="center", fontsize=5, color=GRAY)
        elif Q.values[i, j] < 0.05:
            ax.text(j, i, "*", ha="center", va="center", fontsize=8, color="white" if abs(val) > v * 0.5 else DARK)
    N = csv("N_geo_validation.csv"); tis = dict(zip(N.dataset, N.tcga_histotype)) if N is not None else {}
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels([f"{c}\n({pretty(tis.get(c, '')).lower()})" for c in P.columns]); ax.set_yticks(range(len(P))); ax.set_yticklabels(P.index)
    plt.colorbar(im, ax=ax, fraction=0.05).set_label("log2 fold change, tumor vs. normal", fontsize=6)
    ax.set_title("* FDR < 0.05; n.m. = not measured on the array", fontsize=6.5)


pal("S15"); fig, ax = plt.subplots(figsize=(80 * MM, 100 * MM)); panel(s14, ax, ""); save(fig, "Supplementary_Fig_S15_GEO_genes")


def s15(ax):
    L = hubs[hubs.biotype != "protein-coding"].sort_values("n_histotypes", ascending=False)
    for i, (gid, r) in enumerate(L.iterrows()):
        for j, h in enumerate(H):
            d = ranks[h]; row = d[d.gene_id == gid]
            if len(row):
                pct = row.pct.iloc[0]
                if pct <= CUT:
                    ax.scatter(j, i, s=40, color=ORANGE, edgecolor=DARK, lw=0.4)
                elif pct <= 10:
                    ax.scatter(j, i, s=14, color=SKY, lw=0)
    ax.set_xticks(range(len(H))); ax.set_xticklabels([pretty(h) for h in H], rotation=60, ha="right")
    ax.set_yticks(range(len(L))); ax.set_yticklabels([f"{s} ({n})" for s, n in zip(L.symbol, L.n_histotypes)]); ax.invert_yaxis()
    ax.set_title(f"Non-coding multi-cancer hubs; (n) = cancers with the gene in top {CUT}%", fontsize=7, pad=24); ax.set_xlim(-0.6, len(H) - 0.4)
    ax.scatter([], [], s=40, color=ORANGE, edgecolor=DARK, lw=0.4, label=f"top {CUT}%"); ax.scatter([], [], s=14, color=SKY, label="top 10% (not top 2%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2)
    ax.grid(color=LIGHT, lw=0.5); ax.set_axisbelow(True)


pal("S10"); fig, ax = plt.subplots(figsize=(120 * MM, max(60, 6 * n_lnc + 30) * MM)); panel(s15, ax, ""); save(fig, "Supplementary_Fig_S10_lncRNA_hubs")

print("Made:", ", ".join(DONE))
print("Skipped panels:" if SKIPPED else "No panels skipped.")
for s in SKIPPED:
    print("  ", s)
print("Figures with possible overlaps:", ", ".join(N_OVERLAP) if N_OVERLAP else "none")
print("Output folder:", FIG)


