"""Step 3: Generate publication-grade 300-DPI Main Figures (Fig 1 - Fig 5) for PA-ConST."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

# Nature / Bioinformatics clean typography and colorblind-safe palette
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#E69F00",
    "coral": "#D55E00",
    "sky": "#56B4E9",
    "purple": "#7A5195",
    "gray": "#7F8C8D",
    "green": "#009E73",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"[FIG SAVED] {name}.png / .pdf")


def make_fig1_framework() -> None:
    """Figure 1: Conceptual diagram of the two pitfalls & PA-ConST closed-loop framework."""
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="white"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", fc=fc, ec=ec, lw=1.6
        )
        ax.add_patch(rect)
        # Header band
        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.52), w, 0.52, boxstyle="round,pad=0.08,rounding_size=0.12", fc=ec, ec=ec, lw=0
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center", color=title_color, fontweight="bold", fontsize=9.0)
        ax.text(x + w / 2, y + (h - 0.52) / 2, body, ha="center", va="center", color="#1A1A1A", fontsize=8.0, linespacing=1.35)

    def arrow(x0, y0, x1, y1, color="#2C3E50"):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.6, color=color),
        )

    ax.text(6.0, 4.95, "PA-ConST: Predictability-Aware Training & Mean-Decorrelated Spatial Conformal Calibration",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])

    # Left: Input + Frozen Pathology FM
    box(0.2, 2.35, 2.3, 2.1, "1. Frozen Pathology FM",
        "H&E Whole-Slide Patches\n+ Spatial Coordinates\n(Phikon-v2 / UNI / DINOv2)\n→ Spot Embeddings h_i",
        "#F4F8FB", PALETTE["navy"])

    # Bottom-left: Leak-free Train-Fold EPS
    box(0.2, 0.25, 2.3, 1.65, "Leak-Free Train EPS",
        "k-NN Graph on Train h_i\nGMRF Laplacian Score:\nEPS_g = -log(Geary's C)\n(Zero Test Leakage)",
        "#EDF7F6", PALETTE["teal"])

    # Middle-top: Module A
    box(3.1, 2.35, 2.8, 2.1, "Module A: Gradient Gating",
        "Shared Spatial-GAT Adapter z_i\nStraight-Through Gate α_g(EPS):\nz_gated = α_g z + (1-α_g) sg(z)\n• Blocks low-EPS gradient noise\n• Full head update for all genes",
        "#FFF8EB", PALETTE["amber"])

    # Middle-bottom: Module B
    box(3.1, 0.25, 2.8, 1.65, "Module B: Orthogonal Risk",
        "Breaks Mean-Redundancy:\n• Gene Risk: r_gene = -z(EPS_g)\n• Morph OOD: k-NN + Mahalanobis\n• Local Morph Residual Var",
        "#FDF2EE", PALETTE["coral"])

    # Right-top: Module C
    box(6.5, 1.85, 2.55, 2.6, "Module C: Localized CP",
        "Disjoint Calibration Patients\nNonconformity E = |y - μ| / s_hat\nMorphology-RBF Kernel Weights:\nω(h_test, h_cal)\n→ Finite-Sample Valid\nIntervals [μ - q·s, μ + q·s]",
        "#F5F0FA", PALETTE["purple"])

    # Far-right: Downstream Trustworthy Spatial Biology
    box(9.55, 0.25, 2.25, 4.2, "Trustworthy Spatial ST",
        "1. Higher Cross-Patient\n   PCC on High-EPS Genes\n\n2. Informative Uncertainty\n   (Controlled for Mean μ)\n\n3. OOD Domain-Shift\n   Auto-Expansion\n\n4. Cleaner Spatial Domains\n   (↑ ARI/NMI, ↓ DE FDR)",
        "#EEF8F4", PALETTE["green"])

    # Connecting arrows
    arrow(1.35, 2.35, 1.35, 1.98, PALETTE["teal"])
    arrow(2.58, 3.4, 3.04, 3.4, PALETTE["navy"])
    arrow(2.58, 1.1, 3.04, 1.1, PALETTE["teal"])
    arrow(2.58, 1.4, 3.04, 2.65, PALETTE["teal"])
    arrow(2.58, 2.7, 3.04, 1.5, PALETTE["navy"])
    arrow(5.98, 3.4, 6.44, 3.4, PALETTE["amber"])
    arrow(5.98, 1.1, 6.44, 2.4, PALETTE["coral"])
    arrow(9.13, 3.15, 9.48, 3.15, PALETTE["purple"])
    arrow(5.98, 0.7, 9.48, 0.7, PALETTE["coral"])

    save_fig(fig, "Fig1_architecture_overview")


def make_fig2_scaling_and_module_a() -> None:
    """Figure 2: FM Scaling Ceiling across EPS quantiles + Gradient Conflict + Module A Gains."""
    sc_h = pd.read_csv(TAB_DIR / "exp1_scaling_her2st.csv")
    sc_c = pd.read_csv(TAB_DIR / "exp1_scaling_cscc.csv")
    ma_h = pd.read_csv(TAB_DIR / "exp2_module_a_her2st.csv")
    ma_c = pd.read_csv(TAB_DIR / "exp2_module_a_cscc.csv")
    gc_h = pd.read_csv(TAB_DIR / "exp2_grad_conflict_her2st.csv")
    gc_c = pd.read_csv(TAB_DIR / "exp2_grad_conflict_cscc.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # Panel (a): Scaling Ceiling across EPS quantiles Q1-Q4 (SpatialGAT, HER2ST)
    ax = axes[0]
    sub = sc_h[sc_h["arch"] == "SpatialGAT"]
    enc_order = ["resnet50", "dinov2_base", "phikon", "phikon_v2"]
    enc_labels = ["ResNet50\n(ImageNet)", "DINOv2-B\n(General)", "Phikon\n(40M Path)", "Phikon-v2\n(460M Path)"]
    q_cols = ["pcc_Q1", "pcc_Q2", "pcc_Q3", "pcc_Q4"]
    q_names = ["Q1 (Lowest EPS)", "Q2", "Q3", "Q4 (Highest EPS)"]
    q_colors = [PALETTE["gray"], PALETTE["sky"], PALETTE["teal"], PALETTE["navy"]]

    x = np.arange(len(enc_order))
    for q_col, q_name, col in zip(q_cols, q_names, q_colors):
        means = [sub[sub["encoder"] == e][q_col].mean() for e in enc_order]
        sems = [sub[sub["encoder"] == e][q_col].sem() for e in enc_order]
        ax.errorbar(x, means, yerr=sems, marker="o", lw=2.0, capsize=3, label=q_name, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(enc_labels, fontsize=8)
    ax.set_ylabel("Cross-Patient Pearson Correlation (PCC)")
    ax.set_title("a | FM Scaling Ceiling by EPS Quantile (HER2ST)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (b): Gradient Conflict Trajectory (High-EPS vs Low-EPS cosine similarity)
    ax = axes[1]
    for df_g, lbl, col in [(gc_h, "HER2ST (Breast)", PALETTE["coral"]), (gc_c, "cSCC (Skin)", PALETTE["purple"])]:
        g_agg = df_g.groupby("epoch_idx")["grad_cosine_high_vs_low"].agg(["mean", "sem"]).reset_index()
        ax.plot(g_agg["epoch_idx"], g_agg["mean"], marker="s", lw=2.0, color=col, label=lbl)
        ax.fill_between(
            g_agg["epoch_idx"],
            g_agg["mean"] - g_agg["sem"],
            g_agg["mean"] + g_agg["sem"],
            color=col,
            alpha=0.18,
        )
    ax.axhline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Gradient Cosine Sim (Q4 vs Q1 EPS)")
    ax.set_title("b | Shared-Backbone Gradient Conflict")
    ax.legend(loc="best")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (c): Module A High-EPS (Q4) Cross-Patient PCC across HVG scales (HER2ST & cSCC)
    ax = axes[2]
    df_ma = pd.concat([ma_h, ma_c], ignore_index=True)
    sub_ma = df_ma[df_ma["n_genes"] == 1000]
    methods = ["Ridge", "MLP_Uniform", "SpatialGAT_Uniform", "PA-ConST_SmoothGate", "PA-ConST_HardStop", "PA-ConST_HybridStop"]
    short = ["Ridge", "MLP", "GAT\n(Unif)", "Smooth\nGate", "Hard\nStop", "PA-ConST\n(Hybrid)"]
    x = np.arange(len(methods))
    w = 0.36
    for offset, coh, col, lbl in [(-w / 2, "her2st", PALETTE["navy"], "HER2ST"), (w / 2, "cscc", PALETTE["teal"], "cSCC")]:
        c_sub = sub_ma[sub_ma["cohort"] == coh]
        means = [c_sub[c_sub["method"] == m]["pcc_Q4"].mean() for m in methods]
        sems = [c_sub[c_sub["method"] == m]["pcc_Q4"].sem() for m in methods]
        ax.bar(x + offset, means, width=w, yerr=sems, capsize=2.5, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_ylabel("Q4 (High-EPS) Cross-Patient PCC")
    ax.set_title("c | Module A Gating Gain (1,000 HVGs)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig2_scaling_and_negative_transfer")


def make_fig3_uncertainty_and_conformal() -> None:
    """Figure 3: Mean-Redundancy Collapse vs PA-ConST + Unexpected-Error AUROC + Coverage-Width."""
    u_h = pd.read_csv(TAB_DIR / "exp3_uncertainty_conformal_her2st.csv")
    u_c = pd.read_csv(TAB_DIR / "exp3_uncertainty_conformal_cscc.csv")
    df = pd.concat([u_h, u_c], ignore_index=True)

    methods = [
        "HistologyFree_Marginal",
        "Gaussian_NLL",
        "MC_Dropout",
        "Deep_Ensemble_5x",
        "SplitConformal_Uniform",
        "OOD_EPS_GlobalCP",
        "PA-ConST_Full_LocalCP",
    ]
    labels = {
        "HistologyFree_Marginal": "Hist-Free\nMarginal",
        "Gaussian_NLL": "Gaussian\nNLL",
        "MC_Dropout": "MC\nDropout",
        "Deep_Ensemble_5x": "Deep\nEnsemble",
        "SplitConformal_Uniform": "SplitCP\n(Uniform)",
        "OOD_EPS_GlobalCP": "OOD-EPS\n(GlobalCP)",
        "PA-ConST_Full_LocalCP": "PA-ConST\n(LocalCP)",
    }
    colors = [
        PALETTE["gray"],
        PALETTE["coral"],
        PALETTE["amber"],
        PALETTE["sky"],
        PALETTE["purple"],
        PALETTE["teal"],
        PALETTE["navy"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel (a): Raw Error SCC vs Mean-Controlled Partial Error SCC (HER2ST)
    ax = axes[0]
    agg_h = u_h.groupby("method")[["raw_err_scc", "partial_err_scc", "mean_u_coupling"]].mean().reindex(methods)
    x = np.arange(len(methods))
    w = 0.36
    ax.bar(x - w / 2, agg_h["raw_err_scc"], width=w, color=PALETTE["sky"], alpha=0.85, label="Raw Spearman(u, |e|)")
    ax.bar(x + w / 2, agg_h["partial_err_scc"], width=w, color=PALETTE["navy"], alpha=0.95, label="Mean-Controlled Partial SCC")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in methods], fontsize=7.2)
    ax.set_ylabel("Error Rank Correlation")
    ax.set_title("a | Breaking Mean-Redundancy (HER2ST)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (b): Unexpected-Error Detection AUROC across both cohorts
    ax = axes[1]
    for offset, (dsub, coh_lbl, col) in [(-w / 2, (u_h, "HER2ST", PALETTE["navy"])), (w / 2, (u_c, "cSCC", PALETTE["teal"]))]:
        means = [dsub[dsub["method"] == m]["unexp_err_auroc_resid"].mean() for m in methods]
        sems = [dsub[dsub["method"] == m]["unexp_err_auroc_resid"].sem() for m in methods]
        ax.bar(x + offset, means, width=w, yerr=sems, capsize=2.2, color=col, alpha=0.9, label=coh_lbl)
    ax.axhline(0.5, color=PALETTE["coral"], ls="--", lw=1.1, label="Random (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in methods], fontsize=7.2)
    ax.set_ylim(0.45, max(0.75, df.groupby("method")["unexp_err_auroc_resid"].mean().max() + 0.06))
    ax.set_ylabel("Unexpected-Error AUROC (Residualized)")
    ax.set_title("b | Detecting Unexpected Errors (After Controlling μ)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (c): Conformal Calibration Pareto (Empirical Coverage vs Winkler Score, HER2ST)
    ax = axes[2]
    agg_c = u_h.groupby("method")[["coverage", "mpiw", "winkler_score"]].mean().reindex(methods)
    for m, col in zip(methods, colors):
        row = agg_c.loc[m]
        size = 140 if "PA-ConST" in m else 85
        marker = "*" if "PA-ConST" in m else "o"
        ax.scatter(row["mpiw"], row["coverage"], s=size, color=col, marker=marker, zorder=4, edgecolor="black", lw=0.6)
        ax.annotate(
            labels[m].replace("\n", " "),
            (row["mpiw"], row["coverage"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.2,
            color="#222222",
        )
    ax.axhline(0.90, color=PALETTE["green"], ls="--", lw=1.2, label="Nominal 90% Target")
    ax.set_xlabel("Mean Prediction Interval Width (MPIW ↓ sharper)")
    ax.set_ylabel("Empirical Coverage (Target = 0.90)")
    ax.set_title("c | Conformal Calibration vs Sharpness")
    ax.legend(loc="lower right")
    ax.grid(True, ls="--", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, "Fig3_mean_decorrelated_uncertainty")


def make_fig4_ablation_shift_spatial() -> None:
    """Figure 4: Component Ablations + Cross-Cohort Domain Shift + Spatial Uncertainty Map."""
    ab_h = pd.read_csv(TAB_DIR / "exp4_ablation_her2st.csv")
    sh = pd.read_csv(TAB_DIR / "exp4b_cross_cohort_shift.csv")

    case_files = sorted(TAB_DIR.glob("case_study_*.npz"))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

    # Panel (a): Module B+C Component Ablation (Partial Error SCC & Winkler Score)
    ax = axes[0]
    ab_order = [
        "Full (Ale+OOD+EPS+LocalVar+LocalCP)",
        "w/o LocalCP (Global SplitCP)",
        "w/o Aleatoric (OOD+EPS+LocalVar)",
        "w/o OOD (Ale+EPS+LocalVar)",
        "w/o EPS (Ale+OOD+LocalVar)",
        "w/o LocalVar (Ale+OOD+EPS)",
        "OOD Only",
    ]
    ab_short = ["Full PA-ConST", "w/o LocalCP", "w/o Aleatoric", "w/o OOD", "w/o EPS", "w/o LocalVar", "OOD Only"]
    agg_ab = ab_h.groupby("ablation")[["partial_err_scc", "unexp_err_auroc_resid"]].mean().reindex(ab_order)
    y = np.arange(len(ab_order))
    cols = [PALETTE["navy"]] + [PALETTE["teal"]] * 4 + [PALETTE["gray"]] * 2
    ax.barh(y, agg_ab["partial_err_scc"], color=cols, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(ab_short, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Mean-Controlled Partial Error SCC ↑")
    ax.set_title("a | Module B+C Component Ablation (HER2ST)")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # Panel (b): Severe Cross-Cohort Domain Shift (HER2ST Breast -> cSCC Skin)
    ax = axes[1]
    m_order = ["Gaussian_NLL", "SplitConformal_Uniform", "OOD_EPS_GlobalCP", "PA-ConST_Full_LocalCP"]
    m_short = ["Gaussian\nNLL", "SplitCP\n(Uniform)", "OOD-EPS\n(GlobalCP)", "PA-ConST\n(LocalCP)"]
    sh_sub = sh.set_index("method").reindex(m_order)
    x = np.arange(len(m_order))
    w = 0.36
    ax.bar(x - w / 2, sh_sub["coverage"], width=w, color=PALETTE["teal"], label="OOD Coverage (Target 0.90)")
    ax.bar(x + w / 2, sh_sub["unexp_err_auroc_resid"], width=w, color=PALETTE["coral"], label="Unexpected-Error AUROC")
    ax.axhline(0.90, color=PALETTE["green"], ls="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(m_short, fontsize=8)
    ood_ratio = float(sh["ood_shift_ratio"].iloc[0])
    ax.set_title(f"b | Cross-Organ Shift: Breast→Skin (OOD ×{ood_ratio:.2f})")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (c): Spatial Map on Held-Out Patient Slide (OOD Risk vs Real Error)
    ax = axes[2]
    if case_files:
        cs = np.load(case_files[0], allow_pickle=True)
        coords = cs["pixel_coords"]
        pa_err = cs["pa_err"].mean(axis=1)
        pa_w = cs["pa_width"].mean(axis=1)
        sid = str(cs["slide_id"])
        sc = ax.scatter(coords[:, 0], -coords[:, 1], c=pa_w, cmap="magma", s=26, edgecolors="none")
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("PA-ConST Interval Width", fontsize=8)
        from scipy.stats import spearmanr

        rho = spearmanr(pa_w, pa_err)[0]
        ax.set_title(f"c | Spatial Uncertainty Map (Held-Out {sid}, ρ={rho:.2f})")
        ax.set_xlabel("Slide X (px)")
        ax.set_ylabel("Slide Y (px)")
        ax.set_aspect("equal")
    else:
        ax.text(0.5, 0.5, "No case study slide saved", ha="center", va="center")

    fig.tight_layout()
    save_fig(fig, "Fig4_ablation_shift_spatial")


def make_fig5_downstream_biology() -> None:
    """Figure 5: Downstream Spatial Domain Clustering (ARI/NMI) & DE-FDR on Pathologist Slides."""
    bio_path = TAB_DIR / "exp5_downstream_biology_her2st.csv"
    if not bio_path.exists():
        print("[WARN] Missing exp5_downstream_biology_her2st.csv")
        return
    bio = pd.read_csv(bio_path)
    case_files = sorted(TAB_DIR.glob("case_study_*.npz"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    strat_order = [
        "Predicted_All_1000",
        "Filtered_Top50_EPS",
        "Filtered_Top50_PAConST_Joint",
        "Filtered_Top25_EPS",
        "Filtered_Top25_PAConST_Joint",
    ]
    strat_short = ["All 1,000\nPredicted", "Top 50%\nEPS", "Top 50%\nPA-ConST", "Top 25%\nEPS", "Top 25%\nPA-ConST"]

    # Panel (a): Spatial Domain Clustering ARI & NMI against board-certified pathologist labels
    ax = axes[0]
    x = np.arange(len(strat_order))
    w = 0.36
    ari_m = [bio[bio["strategy"] == s]["ari"].mean() for s in strat_order]
    ari_s = [bio[bio["strategy"] == s]["ari"].sem() for s in strat_order]
    nmi_m = [bio[bio["strategy"] == s]["nmi"].mean() for s in strat_order]
    nmi_s = [bio[bio["strategy"] == s]["nmi"].sem() for s in strat_order]
    ax.bar(x - w / 2, ari_m, width=w, yerr=ari_s, capsize=2.5, color=PALETTE["navy"], label="ARI vs Pathologist")
    ax.bar(x + w / 2, nmi_m, width=w, yerr=nmi_s, capsize=2.5, color=PALETTE["teal"], label="NMI vs Pathologist")
    oracle_ari = bio[bio["strategy"] == "True_ST_Oracle"]["ari"].mean()
    ax.axhline(oracle_ari, color=PALETTE["green"], ls="--", lw=1.2, label=f"True ST Oracle ARI ({oracle_ari:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(strat_short, fontsize=7.6)
    ax.set_ylabel("Clustering Agreement")
    ax.set_title("a | Spatial Domain Recovery (Pathologist GT)")
    ax.legend(loc="upper left", fontsize=7.3)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (b): Tumor vs Non-Tumor Differential Expression FDR & Precision
    ax = axes[1]
    fdr_m = [bio[bio["strategy"] == s]["de_fdr"].mean() for s in strat_order]
    fdr_s = [bio[bio["strategy"] == s]["de_fdr"].sem() for s in strat_order]
    prec_m = [bio[bio["strategy"] == s]["de_precision"].mean() for s in strat_order]
    prec_s = [bio[bio["strategy"] == s]["de_precision"].sem() for s in strat_order]
    ax.bar(x - w / 2, fdr_m, width=w, yerr=fdr_s, capsize=2.5, color=PALETTE["coral"], label="DE False Discovery Rate (↓)")
    ax.bar(x + w / 2, prec_m, width=w, yerr=prec_s, capsize=2.5, color=PALETTE["green"], label="DE Precision (↑)")
    ax.set_xticks(x)
    ax.set_xticklabels(strat_short, fontsize=7.6)
    ax.set_ylabel("Rate / Score")
    ax.set_title("b | Tumor-vs-Stroma DE Reliability")
    ax.legend(loc="best", fontsize=7.5)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (c): Pathologist Ground-Truth Regions on Held-Out Slide
    ax = axes[2]
    if case_files:
        cs = np.load(case_files[0], allow_pickle=True)
        coords = cs["pixel_coords"]
        lbls = cs["labels"].astype(str)
        sid = str(cs["slide_id"])
        uniq = sorted([u for u in np.unique(lbls) if u != "undetermined"])
        cmap = plt.get_cmap("tab10")
        for idx, u in enumerate(uniq):
            m = lbls == u
            ax.scatter(coords[m, 0], -coords[m, 1], s=22, color=cmap(idx % 10), label=u, alpha=0.9)
        ax.set_title(f"c | Pathologist Regions ({sid}, Held-Out)")
        ax.set_xlabel("Slide X (px)")
        ax.set_ylabel("Slide Y (px)")
        ax.set_aspect("equal")
        ax.legend(loc="best", fontsize=6.5, markerscale=0.9)

    fig.tight_layout()
    save_fig(fig, "Fig5_downstream_biology")


def main() -> None:
    make_fig1_framework()
    make_fig2_scaling_and_module_a()
    make_fig3_uncertainty_and_conformal()
    make_fig4_ablation_shift_spatial()
    make_fig5_downstream_biology()
    print("[ALL FIGURES GENERATED]")


if __name__ == "__main__":
    main()
