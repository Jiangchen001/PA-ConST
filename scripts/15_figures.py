"""Generate every panel from the revised fold outputs and the held-out CRC section."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from pa_const.revision import *

F = R / "figures"
F.mkdir(exist_ok=True)
C = ["her2st", "cscc", "visium_brca", "visium_crc"]
L = ["HER2ST", "cSCC", "BRCA", "CRC"]
colors = ["#21618c", "#cb5a36", "#298478", "#73548f"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.labelcolor": "#213848",
        "axes.edgecolor": "#8195a3",
        "xtick.color": "#233741",
        "ytick.color": "#233741",
    }
)


def read(k):
    return pd.read_csv(R / f"{k}.csv")


def save(fig, name):
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06, dpi=250)
    plt.close(fig)


def key(fig, labels, cols):
    fig.legend(
        [Line2D([0], [0], color=color, marker="o", ms=4) for color in cols],
        labels,
        ncol=len(labels),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
    )


def patients():
    df = read("patient_deltas")
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True, layout="constrained")
    for ax, k, title in zip(
        axes, ["Q4", "all", "Q1"], ["a   High EPS", "b   All genes", "c   Low EPS"]
    ):
        ax.axvline(0, color="#7b8792", lw=1, ls="--")
        for i, c in enumerate(C):
            a = df[(df.n == 3000) & (df.cohort == c)]
            ax.scatter(
                a[k],
                3 - i + np.linspace(-0.19, 0.19, len(a)),
                color=colors[i],
                s=17,
                alpha=0.8,
            )
            ax.scatter(a[k].mean(), 3 - i, color="black", marker="D", s=23)
        ax.set(
            yticks=range(4),
            yticklabels=L[::-1],
            xlabel="Change in Pearson r",
            title=title,
            xlim=(-0.05, 0.05),
        )
        ax.set_xlim(min(-0.03, df[k].min() - 0.003), max(0.03, df[k].max() + 0.003))
    save(fig, "patients")
    g = read("trajectory")
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.55), layout="constrained")
    for i, c in enumerate(C):
        a = g[(g.cohort == c) & (g.n == 1000)]
        for ax, k in zip(axes, ["mean", "negative"]):
            ax.plot(a.step, a[k], color=colors[i], lw=1.5, marker="o", ms=2)
    axes[0].axhline(0, color="gray", ls="--", lw=0.7)
    axes[0].set(title="a   Mean gradient cosine", xlabel="Update")
    axes[1].set(
        title="b   Fraction of negative cosines", xlabel="Update", ylim=(-0.05, 1.05)
    )
    key(fig, L, colors)
    save(fig, "gradients")


def intervals():
    it = read("intervals")
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.55), layout="constrained")
    for i, (ax, c) in enumerate(zip(axes, C)):
        ax.plot([0.65, 1], [0.65, 1], ls="--", lw=1, color="gray")
        for j, m in enumerate(["Local", "Split", "NLL"]):
            a = it[(it.method == m) & (it.cohort == c)].groupby("level").coverage.mean()
            ax.plot(a.index, a, color=colors[j], marker=["o", "s", "^"][j], ms=4)
        ax.set(
            xlim=(0.68, 0.97),
            ylim=(0.58, 0.99),
            title=L[i],
            xlabel="Target",
            xticks=[0.7, 0.8, 0.9, 0.95],
        )
        if i == 0:
            ax.set_ylabel("Observed coverage")
    key(fig, ["Local", "Split", "NLL"], colors[:3])
    save(fig, "coverage")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    for i, c in enumerate(C):
        for j, m in enumerate(["Local", "Split", "NLL"]):
            a = it[(it.cohort == c) & (it.method == m)]
            b = a.groupby("level")[["coverage", "width"]].mean()
            ax[0].plot(
                b.width,
                b.coverage,
                ls=["-", "--", ":"][j],
                color=colors[i],
                marker="o",
                ms=2,
            )
        a = it[(it.cohort == c) & (it.method == "Local") & (it.level == 0.9)]
        ax[1].scatter(
            i + np.linspace(-0.13, 0.13, len(a)), a.coverage, c=colors[i], s=23
        )
    ax[0].set(
        title="a   Mean coverage and width",
        xlabel="Mean width",
        ylabel="Observed coverage",
    )
    ax[1].set(
        title="b   Patient coverage at 90% target", xticks=range(4), xticklabels=L
    )
    for a in ax:
        a.axhline(0.9, color="gray", lw=0.8, ls="--")
    key(fig, L, colors)
    save(fig, "tradeoff")


def biology():
    de = read("discovery")
    de = de[(de.family == "spot") & ((de.keep == 1000) | (de.keep == 250))]
    fig, ax = plt.subplots(1, 3, figsize=(9.7, 2.6), layout="constrained")
    for a, k, title in zip(
        ax, ["fdp", "recall", "f1"], ["a   Empirical FDP", "b   Recall", "c   F1"]
    ):
        for i, c in enumerate(C):
            if i == 1:
                continue
            y = (
                de[de.cohort == c]
                .groupby("filter")[k]
                .mean()
                .loc[["All", "EPS", "Joint"]]
            )
            a.plot(range(3), y, color=colors[i], marker="o")
        a.set(
            xticks=range(3),
            xticklabels=["All", "EPS", "Joint"],
            title=title,
            ylim=(0, 1),
        )
    key(fig, [L[i] for i in [0, 2, 3]], [colors[i] for i in [0, 2, 3]])
    save(fig, "discovery")
    d = Data("visium_crc")
    sid = "SN048_A121573_Rep1"
    f = next(f for f in d.folds if sid in f.test_slides)
    prefix = f"visium_crc_{f.fold_id}"
    genes = pd.read_csv(D / f"{prefix}_genes.csv", keep_default_na=False).gene.tolist()[
        :1000
    ]
    s = d.select([sid], genes)[0]
    y = s["Y"]
    p, u = [
        np.load(D / f"{prefix}_{m}42.npz")["pred"][-len(y) :]
        for m in ["gate", "uniform"]
    ]
    w = np.load(D / f"{prefix}_half.npy") * 2
    x, t = s["pixel"].T
    fig, ax = plt.subplots(3, 7, figsize=(12, 5.1), layout="constrained")
    im = Image.open(s["image"])
    for i, gene in enumerate(["COL1A1", "KRT19", "EPCAM"]):
        k = genes.index(gene)
        vmax = np.quantile(np.concatenate([m[:, k] for m in [y, p, u]]), 0.99)
        for j, a in enumerate(ax[i]):
            if j == 0:
                a.imshow(im)
                a.set_ylabel(gene, fontweight="bold", fontsize=11)
            elif j == 1:
                a.scatter(
                    x,
                    t,
                    c=[
                        (
                            "#be503d"
                            if "tumor" in q
                            else "#aeb8bf" if q == "undetermined" else "#2a7893"
                        )
                        for q in s["labels"]
                    ],
                    s=4,
                    lw=0,
                )
            else:
                vals = [y, u, p, w, abs(y - p)][j - 2][:, k]
                h = a.scatter(
                    x,
                    t,
                    c=vals,
                    cmap="viridis" if j < 5 else "magma",
                    vmin=0,
                    vmax=vmax if j < 5 else np.quantile(vals, 0.99),
                    s=4,
                    lw=0,
                    rasterized=True,
                )
                cb = fig.colorbar(
                    h,
                    ax=a,
                    orientation="horizontal",
                    pad=0.02,
                    aspect=25,
                    shrink=0.83,
                    ticks=[0, h.norm.vmax],
                    format="%.1f",
                )
                cb.ax.tick_params(labelsize=8, length=1)
            a.set(
                xticks=[],
                yticks=[],
                xlim=(min(x) - 30, max(x) + 30),
                ylim=(max(t) + 30, min(t) - 30),
                aspect="equal",
            )
            for sp in a.spines.values():
                sp.set_visible(False)
            if not i:
                a.set_title(
                    [
                        "H&E",
                        "Region",
                        "Measured",
                        "Uniform",
                        "Gated",
                        "Width",
                        "Abs. error",
                    ][j],
                    loc="center",
                )
    save(fig, "crc")


def workflow():
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(11.5, 2.6))
    ax.set(xlim=(0, 11.5), ylim=(0, 2.6))
    ax.axis("off")

    def text(x, y, s, sz=10, c="#173749", bold=False):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha="left",
            fontsize=sz,
            color=c,
            fontweight="bold" if bold else "normal",
        )

    def arrow(x, x2, y):
        ax.annotate(
            "",
            xy=(x2, y),
            xytext=(x, y),
            arrowprops=dict(arrowstyle="->", color="#536a75", lw=1.25),
        )

    for x, w, c, t in [
        (0, 5.85, "#205a81", "A   Training patients"),
        (6.12, 2.48, "#107266", "B   Calibration patient"),
        (8.87, 2.63, "#894927", "C   Test patient"),
    ]:
        ax.add_patch(
            patches.Rectangle((x, 0.08), w, 2.48, fc=c, alpha=0.065, ec="none")
        )
        ax.plot([x, x + w], [2.56, 2.56], lw=2, c=c)
        text(x + 0.12, 2.27, t, 11, c, True)
    text(0.12, 1.8, "Training panel", 10, bold=True)
    text(0.12, 1.4, "Rank genes by variance")
    text(0.12, 1.07, "Compute image-graph EPS")
    for i, v in enumerate([0.08, 0.22, 0.34, 0.42, 0.56, 0.6, 0.67, 0.8, 0.92, 0.98]):
        ax.add_patch(
            patches.Rectangle(
                (0.15 + i * 0.214, 0.24),
                0.155,
                v * 0.54,
                fc="#94acbf" if i < 5 else "#205a81",
            )
        )
    arrow(2.35, 2.9, 1.41)
    text(3, 1.8, "Mean model", 10, bold=True)
    text(3, 1.45, "Gate shared gradients")
    text(3, 1.12, "Auxiliary risk model", 10, bold=True)
    text(3, 0.77, "Inner fit and validation")
    text(3, 0.44, "Estimate scale coefficients")
    arrow(5.62, 6.22, 1.39)
    text(6.25, 1.8, "Residuals", 10, bold=True)
    text(6.25, 1.44, "Scale by estimated risk")
    text(6.25, 1.08, "Quantiles", 10, bold=True)
    text(6.25, 0.74, "Weight by image")
    text(6.25, 0.43, "similarity to prototypes")
    arrow(8.44, 8.98, 1.39)
    text(9.02, 1.8, "Prediction", 10, bold=True)
    text(9.02, 1.44, "H&E and coordinates")
    text(9.02, 1.08, "Evaluation", 10, bold=True)
    text(9.02, 0.74, "Correlation, coverage")
    text(9.02, 0.43, "and discovery agreement")
    save(fig, "workflow")


if __name__ == "__main__":
    workflow()
    patients()
    intervals()
    biology()
