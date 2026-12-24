"""Generate publication-grade figures (300 DPI PNG + vector PDF) for PA-ConST
across all 4 cohorts (HER2ST Breast ST, cSCC Skin ST, Wu2021 Breast 10x Visium,
and Valdeolivas2024 Colorectal 10x Visium).

Figures generated in ``results/figures/``:
  - Fig1_architecture_overview.{png,pdf}
  - Fig2_scaling_and_negative_transfer.{png,pdf}
  - Fig3_mean_decorrelated_uncertainty.{png,pdf}
  - Fig4_ablation_shift_spatial.{png,pdf}
  - Fig5_downstream_biology.{png,pdf}
  - FigS1_multialpha_and_runtime.{png,pdf}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

C = {
    "navy": "#1B3B6F",
    "teal": "#008080",
    "coral": "#E05A47",
    "amber": "#E09F3E",
    "purple": "#6C5B7B",
    "gray": "#8D99AE",
    "green": "#2A9D8F",
    "sky": "#4EA8DE",
    "crimson": "#B23A48",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {FIG_DIR / (name + '.png')} & .pdf")


def make_fig1_framework() -> None:
    """Fig 1: Publication-grade Nature/Bioinformatics-style visual schematic of PA-ConST
    featuring real CRC H&E histology patch, GMRF k-NN graph, straight-through gradient valve,
    pathology OOD manifold diagram, and adaptive localized conformal band."""
    fig = plt.figure(figsize=(15.2, 6.2), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Palette (refined Nature-style muted tones)
    P_NAVY = "#1D3557"
    P_NAVY_BG = "#F3F6FA"
    P_TEAL = "#0F766E"
    P_TEAL_BG = "#EFF9F8"
    P_CORAL = "#C84B31"
    P_CORAL_BG = "#FDF5F3"
    P_PURP = "#5B4B8A"
    P_PURP_BG = "#F6F4FA"
    P_INK = "#1E293B"
    P_MUTED = "#475569"
    P_BORDER = "#CBD5E1"

    def card(x, y, w, h, badge, title, subtitle, bg, accent):
        # Soft drop shadow
        sh = mpatches.FancyBboxPatch(
            (x + 0.04, y - 0.04), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            facecolor="#E2E8F0", edgecolor="none", alpha=0.55, zorder=1,
        )
        ax.add_patch(sh)
        # Main card body
        body = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            facecolor=bg, edgecolor=accent, linewidth=1.35, zorder=2,
        )
        ax.add_patch(body)
        # Top header bar
        hdr_h = 0.56
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            facecolor=accent, edgecolor=accent, linewidth=1.0, zorder=3,
        )
        ax.add_patch(hdr)
        # Square off bottom corners of header
        ax.add_patch(mpatches.Rectangle((x - 0.02, y + h - hdr_h - 0.02), w + 0.04, 0.16, facecolor=accent, edgecolor="none", zorder=3))
        # Badge pill
        circ = mpatches.Circle((x + 0.30, y + h - hdr_h / 2), 0.17, facecolor="white", edgecolor="none", zorder=4)
        ax.add_patch(circ)
        ax.text(x + 0.30, y + h - hdr_h / 2, badge, ha="center", va="center", color=accent, fontsize=9.2, fontweight="bold", zorder=5)
        ax.text(x + 0.56, y + h - hdr_h / 2 + 0.08, title, ha="left", va="center", color="white", fontsize=9.2, fontweight="bold", zorder=5)
        ax.text(x + 0.56, y + h - hdr_h / 2 - 0.13, subtitle, ha="left", va="center", color="#E2E8F0", fontsize=7.2, zorder=5)

    def flow_arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", lw=2.0, color="#334155"),
            zorder=8,
        )
        if label:
            ax.text((x1 + x2) / 2, y1 + 0.15, label, ha="center", va="bottom", fontsize=7.4, color=P_INK, fontweight="bold", zorder=8)

    # Top Figure Title (clean, understated, balanced)
    ax.text(
        7.60, 5.95,
        "PA-ConST: Predictability-Aware Gradient Gating & Mean-Decorrelated Conformal Calibration",
        ha="center", va="center", fontsize=11.6, fontweight="bold", color=P_INK,
    )

    # 4 Main Stage Cards (y = 1.25 .. 5.65, height = 4.40)
    card(0.22, 1.25, 3.20, 4.40, "a", "H&E Input & Frozen FM", "Multi-tier encoders & LOPO split", P_NAVY_BG, P_NAVY)
    card(3.86, 1.25, 3.60, 4.40, "b", "Module A: EPS Gating", "Straight-through noise blocking", P_TEAL_BG, P_TEAL)
    card(7.90, 1.25, 3.45, 4.40, "c", "Module B: OOD–EPS Risk", "Mean-decorrelated scale estimator", P_CORAL_BG, P_CORAL)
    card(11.79, 1.25, 3.19, 4.40, "d", "Module C: Local Conformal", "Morphology-weighted intervals", P_PURP_BG, P_PURP)

    flow_arrow(3.45, 3.45, 3.83, 3.45, r"$h_i$")
    flow_arrow(7.49, 3.45, 7.87, 3.45, r"$\hat{\mu},\hat{\sigma}$")
    flow_arrow(11.38, 3.45, 11.76, 3.45, r"$\hat{s}_{i,g}$")

    # =========================================================================
    # STAGE (a): Real CRC H&E Thumbnail + Multi-Tier FM Stack + Disjoint LOPO
    # =========================================================================
    crc_case = TAB_DIR / "case_study_visium_crc.npz"
    he_inset = fig.add_axes([0.032, 0.57, 0.115, 0.235])
    if crc_case.exists():
        cs = np.load(crc_case, allow_pickle=True)
        he_img, sc_f = _load_he_underlay(cs)
        if he_img is not None:
            h_im, w_im = he_img.shape[:2]
            # Crop tightly around central tissue region
            y0, y1 = int(h_im * 0.25), int(h_im * 0.80)
            x0, x1 = int(w_im * 0.18), int(w_im * 0.82)
            he_inset.imshow(he_img[y0:y1, x0:x1])
            # Draw subtle Visium spot array overlay
            gx, gy = np.meshgrid(np.linspace(25, (x1 - x0) - 25, 7), np.linspace(25, (y1 - y0) - 25, 6))
            he_inset.scatter(gx.ravel(), gy.ravel(), s=12, facecolors="none", edgecolors="#1D3557", linewidths=0.75, alpha=0.85)
            # Highlight one spot patch box
            he_inset.add_patch(mpatches.Rectangle((gx[2, 3] - 24, gy[2, 3] - 24), 48, 48, fill=False, edgecolor="#E05A47", lw=1.6))
    he_inset.set_xticks([])
    he_inset.set_yticks([])
    for sp in he_inset.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(P_NAVY)
        sp.set_linewidth(1.1)
    ax.text(1.36, 3.44, "Routine H&E WSI (Spot Patches)", ha="center", va="top", fontsize=7.4, color=P_INK, fontweight="bold", zorder=6)

    # Small patch zoom badge to the right of H&E + subtle zoom connector
    ax.annotate("", xy=(2.30, 4.28), xytext=(2.18, 4.28), arrowprops=dict(arrowstyle="->,head_width=0.14,head_length=0.20", lw=1.2, ls="--", color="#E05A47"), zorder=6)
    ax.add_patch(mpatches.FancyBboxPatch((2.32, 3.92), 0.94, 0.72, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="white", edgecolor="#E05A47", lw=1.2, zorder=5))
    ax.text(2.79, 4.38, "Spot $i$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#C84B31", zorder=6)
    ax.text(2.79, 4.10, "FP16 Patch\n+ Coords $A$", ha="center", va="center", fontsize=6.7, color=P_MUTED, zorder=6)

    # Stacked Foundation Model Ladder
    tiers = [
        ("ResNet50 (ImageNet)", "#CBD5E1", P_INK),
        ("DINOv2-Base (ViT-B)", "#94A3B8", "white"),
        ("Phikon (40M TCGA)", "#475569", "white"),
        ("Phikon-v2 (460M Path.)", P_NAVY, "white"),
    ]
    ax.text(1.82, 3.12, "Frozen Vision / Pathology FM Tiers", ha="center", va="center", fontsize=7.6, fontweight="bold", color=P_NAVY, zorder=5)
    for idx, (lbl, fc, tc) in enumerate(tiers):
        yy = 2.74 - idx * 0.27
        ax.add_patch(mpatches.FancyBboxPatch((0.46, yy), 2.72, 0.21, boxstyle="round,pad=0.01,rounding_size=0.05", facecolor=fc, edgecolor="none", zorder=5))
        ax.text(1.82, yy + 0.105, lbl, ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold" if idx == 3 else "normal", zorder=6)

    # Strict Disjoint Patient LOPO Strip
    ax.text(1.82, 1.78, "Strict Patient-Level LOPO Split (Zero Leakage)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=P_INK, zorder=5)
    for px, pw, lbl, col in [
        (0.42, 1.18, "Train Pts", "#1D3557"),
        (1.66, 0.74, "Cal Pt", "#D97706"),
        (2.46, 0.76, "Test Pt", "#C84B31"),
    ]:
        ax.add_patch(mpatches.FancyBboxPatch((px, 1.38), pw, 0.26, boxstyle="round,pad=0.01,rounding_size=0.06", facecolor=col, edgecolor="none", zorder=5))
        ax.text(px + pw / 2, 1.51, lbl, ha="center", va="center", fontsize=7.0, color="white", fontweight="bold", zorder=6)

    # =========================================================================
    # STAGE (b): Module A — GMRF k-NN Graph + Straight-Through Gradient Valve
    # =========================================================================
    # Top sub-box: Train-fold GMRF k-NN Graph (Smooth Q4 vs Noisy Q1)
    ax.add_patch(mpatches.FancyBboxPatch((4.04, 3.66), 3.24, 1.28, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#99D5CF", lw=1.0, zorder=4))
    ax.text(5.66, 4.82, r"Train-Fold GMRF-EPS: $\widehat{\mathrm{EPS}}_g = -\log C_s(x_g)$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=P_TEAL, zorder=6)

    rng = np.random.default_rng(7)
    # Mini graph 1 (Q4 Smooth, left)
    gx1 = np.array([4.35, 4.65, 4.95, 4.50, 4.82, 5.10, 4.66])
    gy1 = np.array([4.42, 4.52, 4.44, 4.12, 4.18, 4.10, 3.88])
    edges = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (3, 4), (4, 5), (3, 6), (4, 6)]
    for u, v in edges:
        ax.plot([gx1[u], gx1[v]], [gy1[u], gy1[v]], color="#94A3B8", lw=0.8, zorder=5)
    vals1 = [0.92, 0.85, 0.80, 0.65, 0.60, 0.50, 0.35]
    ax.scatter(gx1, gy1, c=vals1, cmap="YlGnBu", vmin=0, vmax=1, s=44, edgecolors=P_TEAL, linewidths=0.7, zorder=6)
    ax.text(4.72, 3.74, "High EPS (Q4: Smooth)", ha="center", va="center", fontsize=6.6, color=P_TEAL, fontweight="bold", zorder=6)

    # Mini graph 2 (Q1 Noisy, right)
    gx2 = gx1 + 1.85
    gy2 = gy1.copy()
    for u, v in edges:
        ax.plot([gx2[u], gx2[v]], [gy2[u], gy2[v]], color="#94A3B8", lw=0.8, zorder=5)
    vals2 = [0.95, 0.12, 0.88, 0.18, 0.90, 0.10, 0.78]
    ax.scatter(gx2, gy2, c=vals2, cmap="RdYlBu_r", vmin=0, vmax=1, s=44, edgecolors="#B91C1C", linewidths=0.7, zorder=6)
    ax.text(6.57, 3.74, "Low EPS (Q1: Noise)", ha="center", va="center", fontsize=6.6, color="#B91C1C", fontweight="bold", zorder=6)

    # Bottom sub-box: Straight-Through Gradient Gating Schematic
    ax.add_patch(mpatches.FancyBboxPatch((4.04, 1.40), 3.24, 2.08, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#99D5CF", lw=1.0, zorder=4))
    ax.text(5.66, 3.34, "Straight-Through Gradient Valve", ha="center", va="center", fontsize=7.8, fontweight="bold", color=P_INK, zorder=6)

    # Shared Encoder box (left)
    ax.add_patch(mpatches.FancyBboxPatch((4.16, 2.28), 1.05, 0.72, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#E6F4F1", edgecolor=P_TEAL, lw=1.2, zorder=5))
    ax.text(4.685, 2.72, "Shared", ha="center", va="center", fontsize=7.4, fontweight="bold", color=P_TEAL, zorder=6)
    ax.text(4.685, 2.48, "Encoder $z_i$", ha="center", va="center", fontsize=7.2, color=P_INK, zorder=6)
    ax.text(4.685, 2.13, "(GAT / BLEEP\n/ HisToGene)", ha="center", va="top", fontsize=6.2, color=P_MUTED, zorder=6)

    # Q4 Active Head (top right)
    ax.add_patch(mpatches.FancyBboxPatch((6.10, 2.74), 1.06, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#DCFCE7", edgecolor="#15803D", lw=1.1, zorder=5))
    ax.text(6.63, 2.95, r"Q4 Head ($\alpha_g\!\approx\!1$)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#166534", zorder=6)
    # Bidirectional green flow (forward + backward)
    ax.annotate("", xy=(6.08, 2.98), xytext=(5.24, 2.78), arrowprops=dict(arrowstyle="<->,head_width=0.18,head_length=0.25", lw=1.6, color="#15803D"), zorder=6)
    ax.text(5.64, 3.04, "Grad OK", ha="center", va="center", fontsize=6.2, color="#15803D", fontweight="bold", zorder=6)

    # Q1 Gated Head (mid right)
    ax.add_patch(mpatches.FancyBboxPatch((6.10, 2.18), 1.06, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#FEE2E2", edgecolor="#B91C1C", lw=1.1, zorder=5))
    ax.text(6.63, 2.39, r"Q1 Head ($\alpha_g\!=\!0$)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#991B1B", zorder=6)
    # Forward thin arrow + red blocked backward sign
    ax.annotate("", xy=(6.08, 2.42), xytext=(5.24, 2.52), arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.24", lw=1.1, ls="--", color="#B91C1C"), zorder=6)
    ax.add_patch(mpatches.Circle((5.67, 2.47), 0.12, facecolor="#B91C1C", edgecolor="white", lw=0.8, zorder=7))
    ax.text(5.67, 2.47, "×", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=8)
    ax.text(5.67, 2.26, r"$\mathrm{sg}(z_i)$", ha="center", va="center", fontsize=6.5, color="#991B1B", fontweight="bold", zorder=7)

    # Detached Aleatoric Head (bottom right)
    ax.add_patch(mpatches.FancyBboxPatch((6.10, 1.66), 1.06, 0.38, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#FEF3C7", edgecolor="#D97706", lw=1.0, zorder=5))
    ax.text(6.63, 1.85, r"Aleatoric $\hat{\sigma}_{\mathrm{ale}}$", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#92400E", zorder=6)
    ax.annotate("", xy=(6.08, 1.85), xytext=(5.24, 2.32), arrowprops=dict(arrowstyle="->,head_width=0.14,head_length=0.22", lw=1.1, ls=":", color="#B45309"), zorder=6)

    # Clean math equation at bottom of Module A
    ax.text(
        5.66, 1.50,
        r"$\hat{\mu}_{i,g} = \alpha_g W_g^\top z_i + (1\!-\!\alpha_g) W_g^\top \mathrm{sg}(z_i)$",
        ha="center", va="center", fontsize=7.3, color=P_INK, zorder=6,
    )

    # =========================================================================
    # STAGE (c): Module B — Pathology Manifold OOD Diagram + 4-Signal Fusion
    # =========================================================================
    # Top sub-box: 2D Pathology Embedding Manifold
    ax.add_patch(mpatches.FancyBboxPatch((8.08, 3.36), 3.09, 1.58, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#F2B8A9", lw=1.0, zorder=4))
    ax.text(9.625, 4.82, "Frozen Pathology Manifold (Orthogonal to $\\hat{\\mu}$)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=P_CORAL, zorder=6)

    # In-distribution training cluster ellipse + scatter
    ell1 = mpatches.Ellipse((8.95, 4.02), 1.25, 0.82, angle=18, facecolor="#DBEAFE", edgecolor="#3B82F6", lw=1.0, ls="--", alpha=0.65, zorder=5)
    ax.add_patch(ell1)
    tr_pts_x = 8.95 + rng.normal(0, 0.22, 16)
    tr_pts_y = 4.02 + rng.normal(0, 0.14, 16)
    ax.scatter(tr_pts_x, tr_pts_y, s=16, color="#1D4ED8", alpha=0.75, zorder=6)
    ax.text(8.85, 3.50, "Train / Cal Cluster", ha="center", va="center", fontsize=6.4, color="#1D4ED8", fontweight="bold", zorder=6)

    # OOD shifted test spot (star) + distance arrow
    ood_x, ood_y = 10.65, 4.38
    ax.scatter([ood_x], [ood_y], marker="*", s=130, color="#DC2626", edgecolors="white", linewidths=0.5, zorder=7)
    ax.annotate("", xy=(ood_x - 0.10, ood_y - 0.04), xytext=(9.48, 4.12), arrowprops=dict(arrowstyle="<->,head_width=0.18,head_length=0.24", lw=1.4, ls="--", color="#DC2626"), zorder=7)
    ax.text(10.05, 4.42, r"$\tilde{d}_{\mathrm{OOD}}$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#DC2626", zorder=7)
    ax.text(10.62, 3.92, "Unseen / OOD\nOrgan or Platform", ha="center", va="center", fontsize=6.3, color="#991B1B", fontweight="bold", zorder=6)

    # Bottom sub-box: 4-Signal Fusion into Risk Scale s_hat
    ax.add_patch(mpatches.FancyBboxPatch((8.08, 1.40), 3.09, 1.82, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#F2B8A9", lw=1.0, zorder=4))
    ax.text(9.625, 3.08, "Calibrated Risk Scale Fusion (Laplace NLL)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=P_INK, zorder=6)

    sigs = [
        (r"1. Detached Aleatoric $\tilde{\sigma}_{\mathrm{ale}}$", "#FEF3C7", "#92400E"),
        (r"2. Pathology OOD Shift $\tilde{d}_{\mathrm{OOD}}$", "#FEE2E2", "#991B1B"),
        (r"3. Local Neighbor Disp. $\tilde{v}_{\mathrm{morph}}$", "#E0F2FE", "#075985"),
        (r"4. Signed Gene-EPS Prior $r_g^{\mathrm{gene}}$", "#E6F4F1", "#0F766E"),
    ]
    for i, (slbl, sfc, stc) in enumerate(sigs):
        sy = 2.70 - i * 0.31
        ax.add_patch(mpatches.FancyBboxPatch((8.18, sy), 1.98, 0.24, boxstyle="round,pad=0.01,rounding_size=0.05", facecolor=sfc, edgecolor="none", zorder=5))
        ax.text(8.26, sy + 0.12, slbl, ha="left", va="center", fontsize=6.5, color=stc, fontweight="bold", zorder=6)
        ax.plot([10.18, 10.46], [sy + 0.12, 2.34], color="#94A3B8", lw=0.9, zorder=5)

    # Softplus output node
    ax.add_patch(mpatches.FancyBboxPatch((10.46, 2.02), 0.62, 0.64, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor=P_CORAL, edgecolor="none", zorder=6))
    ax.text(10.77, 2.42, r"$\hat{s}_{i,g}$", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold", zorder=7)
    ax.text(10.77, 2.16, "softplus", ha="center", va="center", fontsize=6.0, color="#FDE8E3", zorder=7)
    ax.text(9.625, 1.52, r"Fitted on disjoint $\mathcal{D}_{\mathrm{cal}}$ (zero mean-pull)", ha="center", va="center", fontsize=6.6, color=P_MUTED, zorder=6)

    # =========================================================================
    # STAGE (d): Module C — Localized Conformal Band Plot + 3 Output Badges
    # =========================================================================
    # Top sub-box: Mini Adaptive Conformal Interval Illustration
    ax.add_patch(mpatches.FancyBboxPatch((11.96, 3.16), 2.85, 1.78, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#C5B9E0", lw=1.0, zorder=4))
    ax.text(13.385, 4.82, "Morphology-RBF Weighted Conformal Band", ha="center", va="center", fontsize=7.2, fontweight="bold", color=P_PURP, zorder=6)

    cp_ax = fig.add_axes([0.798, 0.568, 0.172, 0.178])
    xs = np.linspace(0, 10, 45)
    mu_line = 1.8 + 0.45 * np.sin(xs * 0.7)
    # Narrow band in-distribution (left), wider band on OOD/low-EPS spots (right)
    half_w = 0.28 + 0.045 * np.exp(0.32 * (xs - 2.5))
    cp_ax.fill_between(xs, mu_line - half_w, mu_line + half_w, color="#8B5CF6", alpha=0.25, label=r"$\mathcal{C}_{1-\alpha}$")
    cp_ax.plot(xs, mu_line, color=P_PURP, lw=1.6)
    obs_idx = np.linspace(2, 42, 11).astype(int)
    obs_y = mu_line[obs_idx] + rng.uniform(-0.75, 0.75, len(obs_idx)) * half_w[obs_idx]
    cp_ax.scatter(xs[obs_idx], obs_y, s=14, color="#0F766E", edgecolors="white", linewidths=0.4, zorder=5)
    cp_ax.axvline(6.2, color="#DC2626", ls=":", lw=1.0)
    cp_ax.text(2.8, 0.65, "In-Dist.\n(Sharp)", ha="center", va="center", fontsize=6.0, color=P_PURP, fontweight="bold")
    cp_ax.text(8.1, 0.65, "OOD / Low-EPS\n(Safe Wide)", ha="center", va="center", fontsize=6.0, color="#DC2626", fontweight="bold")
    cp_ax.set_xlim(0, 10)
    cp_ax.set_ylim(0.2, 3.8)
    cp_ax.set_xticks([])
    cp_ax.set_yticks([])
    cp_ax.set_ylabel("Expr.", fontsize=6.4, color=P_MUTED, labelpad=2)
    for sp in ("top", "right"):
        cp_ax.spines[sp].set_visible(False)

    ax.text(
        13.385, 3.31,
        r"$\mathcal{C}_{1-\alpha}(i,g)=\hat{\mu}_{i,g}\pm \hat{q}_{1-\alpha}(i,g)\hat{s}_{i,g}$",
        ha="center", va="center", fontsize=7.0, color=P_INK, fontweight="bold", zorder=6,
    )

    # Bottom sub-box: 3 Clinical / Downstream Guarantees
    outs = [
        ("Best Winkler Score (4/4 Cohorts)", r"Multi-$\alpha$ coverage (70%–95%)", P_PURP),
        (r"3 Domain Shifts Safe ($\times 2.3$–$3.7$)", "95.1%–98.1% OOD coverage", P_CORAL),
        ("Downstream DE FDR Control", "HER2ST -24 pp | CRC -7.8 pp", P_TEAL),
    ]
    for i, (ot, osb, oc) in enumerate(outs):
        oy = 2.58 - i * 0.54
        ax.add_patch(mpatches.FancyBboxPatch((11.96, oy), 2.85, 0.44, boxstyle="round,pad=0.02,rounding_size=0.07", facecolor="white", edgecolor=oc, lw=1.1, zorder=5))
        ax.add_patch(mpatches.Rectangle((11.98, oy + 0.04), 0.09, 0.36, facecolor=oc, edgecolor="none", zorder=6))
        ax.text(12.16, oy + 0.29, ot, ha="left", va="center", fontsize=7.0, fontweight="bold", color=oc, zorder=6)
        ax.text(12.16, oy + 0.12, osb, ha="left", va="center", fontsize=6.4, color=P_MUTED, zorder=6)

    # =========================================================================
    # BOTTOM COHORT BENCHMARK BAR (clean 4-card layout, strictly inside bounds!)
    # =========================================================================
    ax.add_patch(mpatches.FancyBboxPatch((0.22, 0.16), 14.76, 0.88, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor="#F8FAFC", edgecolor=P_BORDER, lw=1.1, zorder=2))
    ax.text(
        7.60, 0.88,
        "Multi-Organ & Multi-Platform Evaluation  ·  61 Whole-Slide Sections  ·  25 Patients  ·  48,436 Spots  ·  20 Pathologist-Annotated Slides",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=P_INK, zorder=4,
    )
    cohorts_bar = [
        ("HER2ST (Breast ST)", "8 pts · 36 slides · 13,620 spots", P_NAVY),
        ("cSCC (Skin ST)", "4 pts · 12 slides · 8,671 spots", P_TEAL),
        ("Wu2021 (Breast 10x Visium)", "6 pts · 6 slides · 15,601 spots", P_CORAL),
        ("Valdeolivas2024 (CRC 10x Visium)", "7 pts · 7 slides · 10,544 spots", "#B45309"),
    ]
    cw = 3.46
    gap = 0.22
    start_x = 0.38
    for i, (ct, csb, ccol) in enumerate(cohorts_bar):
        cx = start_x + i * (cw + gap)
        ax.add_patch(mpatches.FancyBboxPatch((cx, 0.24), cw, 0.48, boxstyle="round,pad=0.01,rounding_size=0.07", facecolor="white", edgecolor=ccol, lw=1.0, zorder=4))
        ax.text(cx + cw / 2, 0.56, ct, ha="center", va="center", fontsize=7.3, fontweight="bold", color=ccol, zorder=5)
        ax.text(cx + cw / 2, 0.36, csb, ha="center", va="center", fontsize=6.6, color=P_MUTED, zorder=5)

    save_fig(fig, "Fig1_architecture_overview")


def make_fig2_scaling_and_baselines() -> None:
    """Fig 2: 4-Cohort FM Scaling Ceiling + 3-Organ Gradient Conflict + 3-Seed Baselines (3k HVGs)."""
    sc_h = pd.read_csv(TAB_DIR / "exp1_scaling_her2st.csv")
    sc_c = pd.read_csv(TAB_DIR / "exp1_scaling_cscc.csv")
    sc_v = pd.read_csv(TAB_DIR / "exp1_scaling_visium_brca.csv")
    sc_r = pd.read_csv(TAB_DIR / "exp1_scaling_visium_crc.csv")
    gc_h = pd.read_csv(TAB_DIR / "exp2_grad_conflict_her2st.csv")
    gc_c = pd.read_csv(TAB_DIR / "exp2_grad_conflict_cscc.csv")
    gc_r = pd.read_csv(TAB_DIR / "exp2_grad_conflict_visium_crc.csv")
    b3 = pd.read_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))

    # Panel (a): Scaling Ceiling Q4 vs Q1 across all 4 cohorts (Ridge linear probe)
    ax = axes[0]
    enc_order = ["resnet50", "dinov2_base", "phikon", "phikon_v2"]
    enc_lbls = ["ResNet50", "DINOv2-B", "Phikon", "Phikon-v2"]
    x = np.arange(len(enc_order))
    for df_s, name, col in [
        (sc_h, "HER2ST", C["navy"]),
        (sc_c, "cSCC", C["teal"]),
        (sc_v, "Visium BRCA", C["coral"]),
        (sc_r, "Visium CRC", C["amber"]),
    ]:
        sub = df_s[df_s["arch"] == "Ridge"]
        q4_m = [sub[sub["encoder"] == e]["pcc_Q4"].mean() for e in enc_order]
        q1_m = [sub[sub["encoder"] == e]["pcc_Q1"].mean() for e in enc_order]
        ax.plot(x, q4_m, marker="o", lw=2.0, color=col, label=f"{name} Q4")
        ax.plot(x, q1_m, marker="^", lw=1.3, ls="--", color=col, alpha=0.62, label=f"{name} Q1")
    ax.set_xticks(x)
    ax.set_xticklabels(enc_lbls, fontsize=8.0)
    ax.set_ylim(0.01, 0.255)
    ax.set_ylabel("Cross-Patient Pearson $r$ (Linear Probe)")
    ax.set_title("a | 4-Cohort FM Scaling: Q4 (Solid) vs Q1 (Dashed)")
    ax.legend(ncol=2, fontsize=6.4, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (b): Gradient Conflict Trajectory across 3 organs (Breast ST, Skin ST, Colorectal Visium)
    ax = axes[1]
    for df_g, lbl, col in [
        (gc_h, "HER2ST Breast ST (min = -0.185)", C["coral"]),
        (gc_c, "cSCC Skin ST (min = -0.465)", C["purple"]),
        (gc_r, "Valdeolivas CRC Visium (min = -0.146)", C["amber"]),
    ]:
        agg = df_g.groupby("epoch_idx")["grad_cosine_high_vs_low"].agg(["mean", "sem"]).reset_index()
        ax.plot(agg["epoch_idx"], agg["mean"], marker="s", ms=4.2, lw=1.9, color=col, label=lbl)
        ax.fill_between(agg["epoch_idx"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=col, alpha=0.16)
    ax.axhline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Gradient Cosine Sim (Q4 vs Q1 EPS)")
    ax.set_title("b | Cross-Gene Gradient Conflict (3 Organs)")
    ax.legend(loc="lower right", fontsize=7.0)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (c): 3-Seed Published Baselines + PA-ConST Plug-ins at 3,000 HVGs across all 4 cohorts
    ax = axes[2]
    sub3 = b3[b3["n_genes"] == 3000]
    by_seed = sub3.groupby(["cohort", "method", "seed"])["pcc_Q4"].mean().reset_index()
    methods = ["Ridge", "BLEEP", "BLEEP_EPS_Plugin", "HisToGene_Transformer", "HisToGene_PA_Plugin", "SpatialGAT_Uniform", "PA-ConST_HybridStop"]
    m_lbls = ["Ridge", "BLEEP", "BLEEP\n+EPS", "HisToGene", "HisToGene\n+PA", "GAT\n(Unif)", "PA-ConST"]
    x = np.arange(len(methods))
    w = 0.20
    for off, (coh, clbl, col) in [
        (-1.5 * w, ("her2st", "HER2ST", C["navy"])),
        (-0.5 * w, ("cscc", "cSCC", C["teal"])),
        (0.5 * w, ("visium_brca", "Vis. BRCA", C["coral"])),
        (1.5 * w, ("visium_crc", "Vis. CRC", C["amber"])),
    ]:
        cs = by_seed[by_seed["cohort"] == coh]
        means = [cs[cs["method"] == m]["pcc_Q4"].mean() for m in methods]
        stds = [cs[cs["method"] == m]["pcc_Q4"].std() if len(cs[cs["method"] == m]) > 1 else 0.0 for m in methods]
        ax.bar(x + off, means, width=w, yerr=stds, capsize=1.4, color=col, alpha=0.92, label=clbl)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=6.9)
    ax.set_ylim(0.0, 0.225)
    ax.set_ylabel("Q4 Cross-Patient PCC (3 Seeds, 3k HVGs)")
    ax.set_title("c | Published Baselines & PA-ConST Plug-ins")
    ax.legend(loc="upper left", ncol=2, fontsize=6.9)
    ax.grid(axis="y", ls="--", alpha=0.32)

    fig.tight_layout()
    save_fig(fig, "Fig2_scaling_and_negative_transfer")


def make_fig3_uncertainty_and_tissue() -> None:
    """Fig 3: Uncertainty Comparison incl. TISSUE & Risk Scale s vs Width across all 4 cohorts."""
    u_all = pd.read_csv(TAB_DIR / "upgrade_uncertainty_with_tissue_and_scale.csv")
    u_h3 = pd.read_csv(TAB_DIR / "exp3_uncertainty_conformal_her2st.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))

    # Panel (a): Full 7-method + TISSUE Unexpected-Error AUROC on HER2ST
    ax = axes[0]
    tis_h = u_all[(u_all["cohort"] == "her2st") & (u_all["method"] == "TISSUE_Conformal")]
    s_h = u_all[(u_all["cohort"] == "her2st") & (u_all["method"] == "PA-ConST_RiskScale_s")]
    m_list = [
        ("Deep_Ensemble_5x", "Deep\nEns (5×)", u_h3[u_h3["method"] == "Deep_Ensemble_5x"], C["gray"]),
        ("SplitConformal_Uniform", "SplitCP\n(Unif)", u_h3[u_h3["method"] == "SplitConformal_Uniform"], C["purple"]),
        ("TISSUE_Conformal", "TISSUE\n(NM'24)", tis_h, C["amber"]),
        ("MC_Dropout", "MC\nDrop", u_h3[u_h3["method"] == "MC_Dropout"], C["sky"]),
        ("Gaussian_NLL", "Gauss.\nNLL", u_h3[u_h3["method"] == "Gaussian_NLL"], C["coral"]),
        ("PA-ConST_RiskScale_s", "PA-ConST\n(Scale s)", s_h, C["teal"]),
        ("PA-ConST_Full_LocalCP", "PA-ConST\n(LocalCP)", u_h3[u_h3["method"] == "PA-ConST_Full_LocalCP"], C["navy"]),
    ]
    x = np.arange(len(m_list))
    means = [d["unexp_err_auroc_resid"].mean() for _, _, d, _ in m_list]
    sems = [d["unexp_err_auroc_resid"].sem() for _, _, d, _ in m_list]
    cols = [col for _, _, _, col in m_list]
    ax.bar(x, means, yerr=sems, capsize=2.3, color=cols, alpha=0.92)
    ax.axhline(0.50, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set_ylim(0.48, 0.635)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in m_list], fontsize=6.9)
    ax.set_ylabel("Mean-Controlled Unexpected-Error AUROC ($\\uparrow$)")
    ax.set_title("a | Unexpected-Error Detection (HER2ST)")
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (b): Winkler Score across ALL 4 cohorts
    ax = axes[1]
    cohs = ["her2st", "cscc", "visium_brca", "visium_crc"]
    clbls = ["HER2ST\n(Breast ST)", "cSCC\n(Skin ST)", "Wu2021\n(BRCA Vis.)", "Valdeolivas\n(CRC Vis.)"]
    x = np.arange(len(cohs))
    w = 0.25
    for off, (mkey, mlbl, col) in [
        (-w, ("Gaussian_NLL", "Gaussian NLL", C["coral"])),
        (0.0, ("TISSUE_Conformal", "TISSUE (NM'24)", C["amber"])),
        (w, ("PA-ConST_LocalCP_Width", "PA-ConST (LocalCP)", C["navy"])),
    ]:
        vals = [u_all[(u_all["cohort"] == c) & (u_all["method"] == mkey)]["winkler_score"].mean() for c in cohs]
        errs = [u_all[(u_all["cohort"] == c) & (u_all["method"] == mkey)]["winkler_score"].sem() for c in cohs]
        ax.bar(x + off, vals, width=w, yerr=errs, capsize=2.0, color=col, alpha=0.92, label=mlbl)
    ax.set_ylim(0, 6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, fontsize=7.5)
    ax.set_ylabel("Winkler Interval Score ($\\downarrow$ Better)")
    ax.set_title("b | Conformal Quality Across All 4 Cohorts (90%)")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (c): Spot-Level Mean-Controlled Error Correlation across ALL 4 cohorts
    ax = axes[2]
    for off, (mkey, mlbl, col) in [
        (-w, ("TISSUE_Conformal", "TISSUE (NM'24)", C["amber"])),
        (0.0, ("Gaussian_NLL", "Gaussian NLL", C["coral"])),
        (w, ("PA-ConST_LocalCP_Width", "PA-ConST (LocalCP)", C["navy"])),
    ]:
        vals = [u_all[(u_all["cohort"] == c) & (u_all["method"] == mkey)]["spot_partial_err_scc"].mean() for c in cohs]
        ax.bar(x + off, vals, width=w, color=col, alpha=0.92, label=mlbl)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylim(-0.08, 0.255)
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, fontsize=7.5)
    ax.set_ylabel("Spot-Level Mean-Controlled Partial SCC ($\\uparrow$)")
    ax.set_title("c | Per-Spot Error Ranking (Controlling $\\hat{\\mu}$)")
    ax.legend(loc="upper left", fontsize=7.2)
    ax.grid(axis="y", ls="--", alpha=0.32)

    fig.tight_layout()
    save_fig(fig, "Fig3_mean_decorrelated_uncertainty")


def _load_he_underlay(cs: np.lib.npyio.NpzFile) -> tuple[np.ndarray | None, float]:
    """Load downsampled clean H&E background for crisp spatial overlays."""
    try:
        img_p = Path(str(cs["image_path"]))
        if not img_p.exists():
            return None, 1.0
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        scale = min(1.0, 900.0 / max(w, h))
        if scale < 1.0:
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)
        return np.asarray(im), scale
    except Exception:
        return None, 1.0


def make_fig4_domain_shifts_and_spatial() -> None:
    """Fig 4 (2x2): Three real domain shifts (Breast->Skin ST, ST->Visium Breast, Breast->CRC Visium)
    + Held-out Human Colorectal Cancer H&E spatial uncertainty map."""
    sh_org = pd.read_csv(TAB_DIR / "exp4b_cross_cohort_shift.csv")
    sh_plt = pd.read_csv(TAB_DIR / "upgrade_cross_platform_shift.csv")
    sh_crc = pd.read_csv(TAB_DIR / "upgrade_cross_organ_visium_shift.csv")
    crc_case = TAB_DIR / "case_study_visium_crc.npz"

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # Panel (a): Cross-Organ ST Shift (HER2ST Breast -> cSCC Skin)
    ax = axes[0, 0]
    m_org = ["Gaussian_NLL", "SplitConformal_Uniform", "OOD_EPS_GlobalCP", "PA-ConST_Full_LocalCP"]
    lbl_org = ["Gaussian\nNLL", "SplitCP\n(Unif)", "OOD-EPS\n(Global)", "PA-ConST\n(LocalCP)"]
    s1 = sh_org.set_index("method").reindex(m_org)
    x = np.arange(len(m_org))
    w = 0.36
    b1 = ax.bar(x - w / 2, s1["coverage"], width=w, color=C["teal"], label="OOD Coverage (Target 0.90)")
    b2 = ax.bar(x + w / 2, s1["unexp_err_auroc_resid"], width=w, color=C["coral"], label="Unexpected-Error AUROC")
    ax.axhline(0.90, color=C["green"], ls="--", lw=1.1)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0, 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(lbl_org, fontsize=8.0)
    r1 = float(sh_org["ood_shift_ratio"].iloc[0])
    ax.set_title(f"a | Cross-Organ ST: Breast$\\rightarrow$Skin (OOD $\\times${r1:.2f})")
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (b): Cross-Platform Shift (Legacy ST -> Modern 10x Visium Breast)
    ax = axes[0, 1]
    m_plt = ["Gaussian_NLL", "SplitCP_Uniform", "TISSUE_Conformal", "PA-ConST_Full_LocalCP"]
    lbl_plt = ["Gaussian\nNLL", "SplitCP\n(Unif)", "TISSUE\n(NM'24)", "PA-ConST\n(LocalCP)"]
    s2 = sh_plt.set_index("method").reindex(m_plt)
    x = np.arange(len(m_plt))
    b1 = ax.bar(x - w / 2, s2["coverage"], width=w, color=C["navy"], label="OOD Coverage (Target 0.90)")
    b2 = ax.bar(x + w / 2, s2["unexp_err_auroc_resid"], width=w, color=C["amber"], label="Unexpected-Error AUROC")
    ax.axhline(0.90, color=C["green"], ls="--", lw=1.1)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0, 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(lbl_plt, fontsize=8.0)
    r2 = float(sh_plt["ood_shift_ratio"].iloc[0])
    ax.set_title(f"b | Cross-Platform Breast: ST$\\rightarrow$Visium (OOD $\\times${r2:.2f})")
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (c): Same-Platform Cross-Organ Visium Shift (Wu2021 Breast -> Valdeolivas2024 CRC)
    ax = axes[1, 0]
    m_crc = ["Gaussian_NLL", "SplitCP_Uniform", "TISSUE_Conformal", "PA-ConST_RiskScale_s"]
    lbl_crc = ["Gaussian\nNLL", "SplitCP\n(Unif)", "TISSUE\n(NM'24)", "PA-ConST\n(Scale s / CP)"]
    s3 = sh_crc.set_index("method").reindex(m_crc)
    x = np.arange(len(m_crc))
    b1 = ax.bar(x - w / 2, s3["coverage"], width=w, color=C["purple"], label="OOD Coverage (Target 0.90)")
    b2 = ax.bar(x + w / 2, s3["unexp_err_auroc_resid"], width=w, color=C["crimson"], label="Unexpected-Error AUROC")
    ax.axhline(0.90, color=C["green"], ls="--", lw=1.1)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0, 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(lbl_crc, fontsize=7.9)
    r3 = float(sh_crc["ood_shift_ratio"].iloc[0])
    ax.set_title(f"c | Cross-Organ Visium: Breast$\\rightarrow$CRC (OOD $\\times${r3:.2f})")
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (d): Spatial Uncertainty Map overlaid on held-out Human Colorectal Cancer H&E slide
    ax = axes[1, 1]
    cs_path = crc_case if crc_case.exists() else sorted(TAB_DIR.glob("case_study_*.npz"))[0]
    cs = np.load(cs_path, allow_pickle=True)
    coords = cs["pixel_coords"]
    pa_err = cs["pa_err"].mean(axis=1)
    pa_w = cs["pa_width"].mean(axis=1)
    sid = str(cs["slide_id"])
    he_img, sc_f = _load_he_underlay(cs)
    if he_img is not None:
        ax.imshow(he_img, extent=[0, he_img.shape[1] / sc_f, he_img.shape[0] / sc_f, 0], alpha=0.52)
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=pa_w, cmap="magma", s=9, edgecolors="none", alpha=0.88)
    pad = max(120, 0.08 * (coords[:, 0].max() - coords[:, 0].min()))
    ax.set_xlim(coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ax.set_ylim(coords[:, 1].max() + pad, coords[:, 1].min() - pad)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("PA-ConST Interval Width", fontsize=8.0)
    rho = spearmanr(pa_w, pa_err)[0]
    ax.set_title(f"d | Held-Out CRC Uncertainty ({sid}, $\\rho$={rho:.2f})")
    ax.set_xlabel("Slide X (px)")
    ax.set_ylabel("Slide Y (px)")
    ax.set_aspect("equal")

    fig.tight_layout()
    save_fig(fig, "Fig4_ablation_shift_spatial")


def _simplify_crc_label(raw: str) -> str:
    s = str(raw).lower()
    if s in ("undetermined", "exclude", "nan", ""):
        return "undetermined"
    if "tumor&stroma" in s or "tumor & stroma" in s:
        return "Tumor + Stroma (IC)"
    if "tumor" in s:
        return "Tumor"
    if "stroma" in s:
        return "Fibroblastic Stroma"
    if "non neo" in s or "epithelium" in s:
        return "Mucosa / Epithelium"
    return "Submucosa / Immune"


def make_fig5_downstream_biology() -> None:
    """Fig 5: Downstream Pathologist Validation across ALL 3 annotated cohorts (HER2ST, Wu2021 BRCA,
    Valdeolivas2024 CRC) + Held-out Colorectal Cancer H&E Pathologist Regions."""
    bio_h = pd.read_csv(TAB_DIR / "exp5_downstream_biology_her2st.csv")
    bio_v = pd.read_csv(TAB_DIR / "exp5_downstream_biology_visium_brca.csv")
    bio_r = pd.read_csv(TAB_DIR / "exp5_downstream_biology_visium_crc.csv")
    crc_case = TAB_DIR / "case_study_visium_crc.npz"

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    strat_order = ["Predicted_All_1000", "Filtered_Top50_EPS", "Filtered_Top50_PAConST_Joint", "Filtered_Top25_EPS", "Filtered_Top25_PAConST_Joint"]
    strat_short = ["All 1k\nPred", "Top 50%\nEPS", "Top 50%\nPA-ConST", "Top 25%\nEPS", "Top 25%\nPA-ConST"]
    x = np.arange(len(strat_order))
    w = 0.26

    # Panel (a): Tumor-vs-Non-Tumor DE FDR Reduction across 3 annotated cohorts (19 DE-valid slides)
    ax = axes[0]
    for off, (df_b, lbl, col) in [
        (-w, (bio_h, "HER2ST Breast ST (7 slides)", C["coral"])),
        (0.0, (bio_v, "Wu2021 Breast Vis. (6 slides)", C["purple"])),
        (w, (bio_r, "Valdeolivas CRC Vis. (6 slides)", C["amber"])),
    ]:
        vals = [df_b[df_b["strategy"] == s]["de_fdr"].mean() for s in strat_order]
        errs = [df_b[df_b["strategy"] == s]["de_fdr"].sem() for s in strat_order]
        ax.bar(x + off, vals, width=w, yerr=errs, capsize=1.8, color=col, alpha=0.92, label=lbl)
    ax.set_ylim(0, 0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(strat_short, fontsize=7.4)
    ax.set_ylabel("Tumor-vs-Non-Tumor DE FDR ($\\downarrow$ Better)")
    ax.set_title("a | DE False Discovery Rate Reduction (3 Cohorts)")
    ax.legend(loc="upper right", fontsize=6.9)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (b): DE F1 Improvement across 3 annotated cohorts
    ax = axes[1]
    for off, (df_b, lbl, col) in [
        (-w, (bio_h, "HER2ST Breast ST", C["green"])),
        (0.0, (bio_v, "Wu2021 Breast Visium", C["purple"])),
        (w, (bio_r, "Valdeolivas CRC Visium", C["navy"])),
    ]:
        vals = [df_b[df_b["strategy"] == s]["de_f1"].mean() for s in strat_order]
        errs = [df_b[df_b["strategy"] == s]["de_f1"].sem() for s in strat_order]
        ax.bar(x + off, vals, width=w, yerr=errs, capsize=1.8, color=col, alpha=0.92, label=lbl)
    ax.set_ylim(0, 0.86)
    ax.set_xticks(x)
    ax.set_xticklabels(strat_short, fontsize=7.4)
    ax.set_ylabel("Tumor-vs-Non-Tumor DE F1 ($\\uparrow$ Better)")
    ax.set_title("b | Downstream DE F1 Gain (3 Cohorts)")
    ax.legend(loc="upper left", fontsize=7.2)
    ax.grid(axis="y", ls="--", alpha=0.32)

    # Panel (c): Pathologist Ground-Truth Regions on Held-Out Human Colorectal Cancer Slide
    ax = axes[2]
    cs = np.load(crc_case, allow_pickle=True)
    coords = cs["pixel_coords"]
    lbls = np.array([_simplify_crc_label(v) for v in cs["labels"]])
    sid = str(cs["slide_id"])
    he_img, sc_f = _load_he_underlay(cs)
    if he_img is not None:
        ax.imshow(he_img, extent=[0, he_img.shape[1] / sc_f, he_img.shape[0] / sc_f, 0], alpha=0.48)
    order = ["Tumor", "Tumor + Stroma (IC)", "Fibroblastic Stroma", "Mucosa / Epithelium", "Submucosa / Immune"]
    palette = {
        "Tumor": C["crimson"],
        "Tumor + Stroma (IC)": C["amber"],
        "Fibroblastic Stroma": C["purple"],
        "Mucosa / Epithelium": C["green"],
        "Submucosa / Immune": C["sky"],
    }
    for u in order:
        m = lbls == u
        if m.any():
            ax.scatter(coords[m, 0], coords[m, 1], s=9, color=palette[u], edgecolors="none", label=u, alpha=0.90)
    pad = max(120, 0.08 * (coords[:, 0].max() - coords[:, 0].min()))
    ax.set_xlim(coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ax.set_ylim(coords[:, 1].max() + pad, coords[:, 1].min() - pad)
    ax.set_title(f"c | CRC Pathologist Regions ({sid})")
    ax.set_xlabel("Slide X (px)")
    ax.set_ylabel("Slide Y (px)")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.0, markerscale=1.8)

    fig.tight_layout()
    save_fig(fig, "Fig5_downstream_biology")


def make_fig_s1_multialpha_and_runtime() -> None:
    """Supplementary Fig S1: Multi-alpha Calibration (HER2ST ST & Valdeolivas CRC Visium) + 4-Cohort Runtime."""
    cal = pd.read_csv(TAB_DIR / "upgrade_multialpha_calibration.csv")
    rt = pd.read_csv(TAB_DIR / "upgrade_runtime_vram.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.1))

    for ax, (coh, title) in zip(
        axes[:2],
        [
            ("her2st", "a | Multi-$\\alpha$ Calibration (HER2ST Breast ST)"),
            ("visium_crc", "b | Multi-$\\alpha$ Calibration (Valdeolivas CRC Visium)"),
        ],
    ):
        sub = cal[cal["cohort"] == coh]
        nom = [0.70, 0.80, 0.90, 0.95]
        ax.plot(nom, nom, color="black", ls="--", lw=1.2, label="Ideal $y = x$")
        for mkey, mlbl, col, mk in [
            ("Gaussian_NLL", "Gaussian NLL", C["coral"], "s"),
            ("SplitCP_Uniform", "SplitCP (Unif)", C["purple"], "^"),
            ("TISSUE_Conformal", "TISSUE (NM'24)", C["amber"], "D"),
            ("PA-ConST_LocalCP", "PA-ConST (LocalCP)", C["navy"], "o"),
        ]:
            ms = sub[sub["method"] == mkey].groupby("nominal_cov")["coverage"].mean().reindex(nom)
            ax.plot(nom, ms.values, marker=mk, lw=1.9, color=col, label=mlbl)
        ax.set_xlabel("Nominal Target Coverage ($1 - \\alpha$)")
        ax.set_ylabel("Empirical Held-Out Patient Coverage")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=7.3)
        ax.grid(True, ls="--", alpha=0.3)

    ax = axes[2]
    stages = ["Train-Fold GMRF-EPS (1000 genes)", "Module A Training (70 epochs)", "Module B+C OOD-EPS + LocalCP", "Baseline: Deep Ensemble (5x)"]
    s_lbls = ["GMRF-EPS", "Module A\n(70 ep)", "Module B+C\n(LocalCP)", "Deep Ens\n(5× Base)"]
    x = np.arange(len(stages))
    w = 0.20
    for off, (coh, clbl, col) in [
        (-1.5 * w, ("her2st", "HER2ST", C["navy"])),
        (-0.5 * w, ("cscc", "cSCC", C["teal"])),
        (0.5 * w, ("visium_brca", "Vis. BRCA", C["coral"])),
        (1.5 * w, ("visium_crc", "Vis. CRC", C["amber"])),
    ]:
        sub = rt[rt["cohort"] == coh].set_index("stage").reindex(stages)
        ax.bar(x + off, sub["wall_sec"].values, width=w, color=col, label=clbl)
    ax.set_xticks(x)
    ax.set_xticklabels(s_lbls, fontsize=7.5)
    ax.set_ylabel("Wall-Clock Runtime (s, RTX 4070)")
    ax.set_title("c | 4-Cohort Scalability (<0.28 GB Peak VRAM)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)
    ax.grid(axis="y", ls="--", alpha=0.32)

    fig.tight_layout()
    save_fig(fig, "FigS1_multialpha_and_runtime")


def main() -> None:
    make_fig1_framework()
    make_fig2_scaling_and_baselines()
    make_fig3_uncertainty_and_tissue()
    make_fig4_domain_shifts_and_spatial()
    make_fig5_downstream_biology()
    make_fig_s1_multialpha_and_runtime()
    print("\n[ALL 4-COHORT PUBLICATION FIGURES GENERATED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
