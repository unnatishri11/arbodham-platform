"""Shared pastel palettes, legend placement and overlap check for the ARBODHAM figure scripts."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

DARK = "#2B2F36"

_P = {
    "sky_apricot":  dict(BLUE="#7FA9D4", SKY="#BCD5EE", ORANGE="#F2B279", PINK="#E0A3C2", GREEN="#93C9A4", GRAY="#CDD1D6", SEQ="#4F7FB0"),
    "lilac_coral":  dict(BLUE="#9C8ED6", SKY="#CEC6EE", ORANGE="#F09C8A", PINK="#F3C9A0", GREEN="#8CC7B8", GRAY="#D2CFDB", SEQ="#6C5DB0"),
    "teal_rose":    dict(BLUE="#6FB7B0", SKY="#B5DED9", ORANGE="#E79AA8", PINK="#C7A3D9", GREEN="#B7D58F", GRAY="#CCD4D3", SEQ="#3E8C85"),
    "sage_peri":    dict(BLUE="#8DBF8B", SKY="#C7E3C4", ORANGE="#8EA2DB", PINK="#E9B3C6", GREEN="#E8C987", GRAY="#D0D4CC", SEQ="#5E9A5C"),
    "rose_slate":   dict(BLUE="#D98FA6", SKY="#F1C7D3", ORANGE="#86B3C9", PINK="#E7BE84", GREEN="#9FCBA6", GRAY="#D8D0D3", SEQ="#B05C78"),
    "azure_butter": dict(BLUE="#6EA8D9", SKY="#B6D4EE", ORANGE="#E6C46E", PINK="#D99AB7", GREEN="#95CBA2", GRAY="#CED3D9", SEQ="#3F78AD"),
    "peach_teal":   dict(BLUE="#E8A07A", SKY="#F6CDB5", ORANGE="#7FB2C9", PINK="#C9A6D6", GREEN="#A6CF9A", GRAY="#D7D2CE", SEQ="#C46E45"),
    "mint_plum":    dict(BLUE="#73BFA3", SKY="#B9E2D2", ORANGE="#B48CC8", PINK="#F0B48E", GREEN="#E6D27F", GRAY="#CBD3D0", SEQ="#3F9476"),
}
FIGURE_PALETTE = {
    "Figure_1": "sky_apricot", "Figure_2": "lilac_coral", "Figure_3": "teal_rose", "Figure_4": "sage_peri",
    "Figure_5": "rose_slate", "Figure_6": "azure_butter", "Figure_7": "peach_teal", "Figure_8": "mint_plum",
    "S1": "sky_apricot", "S2": "lilac_coral", "S3": "sage_peri", "S4": "lilac_coral", "S5": "teal_rose",
    "S6": "rose_slate", "S7": "teal_rose", "S8": "azure_butter", "S9": "sage_peri", "S10": "peach_teal",
    "S11": "lilac_coral", "S12": "mint_plum", "S13": "peach_teal", "S14": "sky_apricot", "S15": "rose_slate",
}


def palette(key):
    p = dict(_P[FIGURE_PALETTE.get(key, "sky_apricot")])
    p["CMAP"] = LinearSegmentedColormap.from_list(key + "_seq", ["#FFFFFF", p["SKY"], p["BLUE"], p["SEQ"]])
    p["DIV"] = LinearSegmentedColormap.from_list(key + "_div", ["#5E8FC4", "#A9C8E6", "#FFFFFF", "#F2B3B8", "#D9707C"])
    p["FACE1"], p["FACE2"], p["FACE3"] = (lighten(p[k], 0.72) for k in ("BLUE", "ORANGE", "GREEN"))
    return p


def lighten(c, f=0.7):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def darken(c, f=0.35):
    r, g, b = to_rgb(c)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


STYLE = {"patch.edgecolor": "#6B7078", "patch.linewidth": 0.4, "patch.force_edgecolor": True,
         "lines.linewidth": 1.6, "legend.frameon": False, "legend.handlelength": 1.4}


def _inside(lg, ax, r):
    a, b = lg.get_window_extent(r), ax.get_window_extent(r)
    return a.x0 < b.x1 and a.x1 > b.x0 and a.y0 < b.y1 and a.y1 > b.y0


def legends_outside(fig):
    """Move every legend that sits on top of its plotting area to just below the panel."""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is None or not _inside(lg, ax, r):
            continue
        h, l = ax.get_legend_handles_labels()
        if not h:
            continue
        fs = lg.get_texts()[0].get_fontsize() if lg.get_texts() else 6.5
        lg.remove()
        bb = ax.get_tightbbox(r)
        y = ax.transAxes.inverted().transform((0, bb.y0))[1] - 0.03
        ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, y), ncol=min(len(h), 2 if max(len(s) for s in l) > 22 else 3),
                  frameon=False, fontsize=fs, columnspacing=1.2, handletextpad=0.4)


def _boxes(fig, r):
    out = []
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for loc, t in zip(axis.get_ticklocs(), axis.get_ticklabels()):
                if t.get_text().strip() and t.get_visible() and lo - 1e-9 <= loc <= hi + 1e-9:
                    out.append((i, t.get_text(), t.get_window_extent(r), t.get_rotation() % 90 != 0))
        from matplotlib.text import Text
        for t in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts):
            if t.get_visible() and t.get_text().strip():
                out.append((i, t.get_text().replace("\n", " "), Text.get_window_extent(t, r), t.get_rotation() % 90 != 0))
        lg = ax.get_legend()
        if lg is not None:
            out.append((i, "legend", lg.get_window_extent(r), False))
    for t in fig.texts:
        if t.get_text().strip():
            out.append((-1, t.get_text(), t.get_window_extent(r), False))
    for lg in fig.legends:
        out.append((-1, "figure legend", lg.get_window_extent(r), False))
    return out


def check_overlaps(fig, name):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); B = _boxes(fig, r); found = []
    for a in range(len(B)):
        for b in range(a + 1, len(B)):
            (ia, ta, ba, ra), (ib, tb, bb, rb) = B[a], B[b]
            if ra or rb:
                continue
            w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0); h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if w > 1 and h > 1 and w * h > 0.12 * min(ba.width * ba.height, bb.width * bb.height):
                found.append(f"'{ta[:28]}' x '{tb[:28]}'")
    for i, ax in enumerate(fig.axes):
        pa = ax.get_window_extent(r)
        if not ax.axison:
            continue
        for j, t, bb, _ in B:
            if j not in (i, -1) and min(pa.x1, bb.x1) - max(pa.x0, bb.x0) > 2 and min(pa.y1, bb.y1) - max(pa.y0, bb.y0) > 2:
                found.append(f"'{t[:28]}' runs into panel {i + 1}")
    for f in found[:12]:
        print(f"   OVERLAP {name}: {f}")
    return len(found)
