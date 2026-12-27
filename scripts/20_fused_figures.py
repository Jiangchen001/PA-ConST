"""Generate publication-grade vector PDF figures for PA-ConST v1.1.1 (Fused Bioinformatics edition)."""

import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "results" / "tables"
R = ROOT / "results" / "revision"
FIG_OUT = R / "figures_fused"
FIG_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

NAVY = "#1B3B6F"
TEAL = "#0F766E"
CORAL = "#C0392B"
AMBER = "#D97706"
PURP = "#5B4B8A"
SLATE = "#475569"
LIGHT = "#F8FAFC"


def _load_he_underlay(cs):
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


def make_fig1_overview():
    """Nature/Bioinformatics-style visual schematic with real CRC H&E histology patch,
    GMRF k-NN graphs, straight-through gradient valve, 2D OOD manifold, and soft-RBF band."""
    fig = plt.figure(figsize=(15.2, 6.2), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    P_NAVY, P_NAVY_BG = "#1D3557", "#F3F6FA"
    P_TEAL, P_TEAL_BG = "#0F766E", "#EFF9F8"
    P_CORAL, P_CORAL_BG = "#C84B31", "#FDF5F3"
    P_PURP, P_PURP_BG = "#5B4B8A", "#F6F4FA"
    P_INK, P_MUTED, P_BORDER = "#1E293B", "#475569", "#CBD5E1"

    def card(x, y, w, h, badge, title, subtitle, bg, accent):
        ax.add_patch(FancyBboxPatch((x + 0.04, y - 0.04), w, h, boxstyle="round,pad=0.02,rounding_size=0.16",
                                    facecolor="#E2E8F0", edgecolor="none", alpha=0.55, zorder=1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.16",
                                    facecolor=bg, edgecolor=accent, linewidth=1.35, zorder=2))
        hdr_h = 0.56
        ax.add_patch(FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.02,rounding_size=0.16",
                                    facecolor=accent, edgecolor=accent, linewidth=1.0, zorder=3))
        ax.add_patch(mpatches.Rectangle((x - 0.02, y + h - hdr_h - 0.02), w + 0.04, 0.16,
                                        facecolor=accent, edgecolor="none", zorder=3))
        ax.add_patch(mpatches.Circle((x + 0.30, y + h - hdr_h / 2), 0.17, facecolor="white", edgecolor="none", zorder=4))
        ax.text(x + 0.30, y + h - hdr_h / 2, badge, ha="center", va="center", color=accent, fontsize=9.2, fontweight="bold", zorder=5)
        ax.text(x + 0.56, y + h - hdr_h / 2 + 0.08, title, ha="left", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=5)
        ax.text(x + 0.56, y + h - hdr_h / 2 - 0.13, subtitle, ha="left", va="center", color="#E2E8F0", fontsize=7.1, zorder=5)

    def flow_arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", lw=2.0, color="#334155"), zorder=8)
        if label:
            ax.text((x1 + x2) / 2, y1 + 0.15, label, ha="center", va="bottom", fontsize=7.5, color=P_INK, fontweight="bold", zorder=8)

    ax.text(7.60, 5.95, "PA-ConST: Predictability-Aware Gradient Gating & Zero-Shrinkage Conformal Calibration",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color=P_INK)

    card(0.22, 1.25, 3.20, 4.40, "a", "H&E Input & Frozen FM", "Multi-tier encoders & LOPO split", P_NAVY_BG, P_NAVY)
    card(3.86, 1.25, 3.60, 4.40, "b", "Module A: EPS Gating", "Straight-through noise blocking", P_TEAL_BG, P_TEAL)
    card(7.90, 1.25, 3.45, 4.40, "c", "Module B: Safe OOD Risk", "Zero-shrinkage inner-fold scale", P_CORAL_BG, P_CORAL)
    card(11.79, 1.25, 3.19, 4.40, "d", "Module C: Soft-RBF CP", "Morphology-weighted intervals", P_PURP_BG, P_PURP)

    flow_arrow(3.45, 3.45, 3.83, 3.45, r"$h_i$")
    flow_arrow(7.49, 3.45, 7.87, 3.45, r"$\hat{\mu},\hat{\sigma}$")
    flow_arrow(11.38, 3.45, 11.76, 3.45, r"$\hat{s}_{i,g}$")

    # Stage (a): Real CRC H&E Thumbnail + FM Ladder + Disjoint LOPO
    crc_case = TAB_DIR / "case_study_visium_crc.npz"
    he_inset = fig.add_axes([0.032, 0.57, 0.115, 0.235])
    if crc_case.exists():
        cs = np.load(crc_case, allow_pickle=True)
        he_img, _ = _load_he_underlay(cs)
        if he_img is not None:
            h_im, w_im = he_img.shape[:2]
            y0, y1, x0, x1 = int(h_im * 0.25), int(h_im * 0.80), int(w_im * 0.18), int(w_im * 0.82)
            he_inset.imshow(he_img[y0:y1, x0:x1])
            gx, gy = np.meshgrid(np.linspace(25, (x1 - x0) - 25, 7), np.linspace(25, (y1 - y0) - 25, 6))
            he_inset.scatter(gx.ravel(), gy.ravel(), s=12, facecolors="none", edgecolors="#1D3557", linewidths=0.75, alpha=0.85)
            he_inset.add_patch(mpatches.Rectangle((gx[2, 3] - 24, gy[2, 3] - 24), 48, 48, fill=False, edgecolor="#E05A47", lw=1.6))
    he_inset.set_xticks([]); he_inset.set_yticks([])
    for sp in he_inset.spines.values():
        sp.set_visible(True); sp.set_edgecolor(P_NAVY); sp.set_linewidth(1.1)
    ax.text(1.36, 3.44, "Routine H&E WSI (Spot Patches)", ha="center", va="top", fontsize=7.3, color=P_INK, fontweight="bold", zorder=6)

    ax.annotate("", xy=(2.30, 4.28), xytext=(2.18, 4.28), arrowprops=dict(arrowstyle="->,head_width=0.14,head_length=0.20", lw=1.2, ls="--", color="#E05A47"), zorder=6)
    ax.add_patch(FancyBboxPatch((2.32, 3.92), 0.94, 0.72, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="white", edgecolor="#E05A47", lw=1.2, zorder=5))
    ax.text(2.79, 4.38, "Spot $i$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#C84B31", zorder=6)
    ax.text(2.79, 4.10, "FP16 Patch\n+ Coords $A$", ha="center", va="center", fontsize=6.7, color=P_MUTED, zorder=6)

    tiers = [
        ("ResNet50 (ImageNet)", "#CBD5E1", P_INK),
        ("DINOv2-Base (ViT-B)", "#94A3B8", "white"),
        ("Phikon (40M TCGA)", "#475569", "white"),
        ("Phikon-v2 (460M Path.)", P_NAVY, "white"),
    ]
    ax.text(1.82, 3.12, "Frozen Vision / Pathology FM Tiers", ha="center", va="center", fontsize=7.5, fontweight="bold", color=P_NAVY, zorder=5)
    for idx, (lbl, fc, tc) in enumerate(tiers):
        yy = 2.74 - idx * 0.27
        ax.add_patch(FancyBboxPatch((0.46, yy), 2.72, 0.21, boxstyle="round,pad=0.01,rounding_size=0.05", facecolor=fc, edgecolor="none", zorder=5))
        ax.text(1.82, yy + 0.105, lbl, ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold" if idx == 3 else "normal", zorder=6)

    ax.text(1.82, 1.78, "Donor-Level LOPO Split (Fold-Local HVGs)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=P_INK, zorder=5)
    for px, pw, lbl, col in [(0.42, 1.18, "Train (+Aux)", "#1D3557"), (1.66, 0.74, "Cal Pt", "#D97706"), (2.46, 0.76, "Test Pt", "#C84B31")]:
        ax.add_patch(FancyBboxPatch((px, 1.38), pw, 0.26, boxstyle="round,pad=0.01,rounding_size=0.06", facecolor=col, edgecolor="none", zorder=5))
        ax.text(px + pw / 2, 1.51, lbl, ha="center", va="center", fontsize=6.8, color="white", fontweight="bold", zorder=6)

    # Stage (b): GMRF k-NN Graphs + Straight-Through Gradient Valve
    ax.add_patch(FancyBboxPatch((4.04, 3.66), 3.24, 1.28, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#99D5CF", lw=1.0, zorder=4))
    ax.text(5.66, 4.82, r"Train-Fold GMRF-EPS: $e_g = \mathrm{mean}(-\log C_{s,g})$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=P_TEAL, zorder=6)

    rng = np.random.default_rng(7)
    gx1 = np.array([4.35, 4.65, 4.95, 4.50, 4.82, 5.10, 4.66])
    gy1 = np.array([4.42, 4.52, 4.44, 4.12, 4.18, 4.10, 3.88])
    edges = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (3, 4), (4, 5), (3, 6), (4, 6)]
    for u, v in edges:
        ax.plot([gx1[u], gx1[v]], [gy1[u], gy1[v]], color="#94A3B8", lw=0.8, zorder=5)
    ax.scatter(gx1, gy1, c=[0.92, 0.85, 0.80, 0.65, 0.60, 0.50, 0.35], cmap="YlGnBu", vmin=0, vmax=1, s=44, edgecolors=P_TEAL, linewidths=0.7, zorder=6)
    ax.text(4.72, 3.74, "High EPS (Q4: Smooth)", ha="center", va="center", fontsize=6.6, color=P_TEAL, fontweight="bold", zorder=6)

    gx2 = gx1 + 1.85
    for u, v in edges:
        ax.plot([gx2[u], gx2[v]], [gy1[u], gy1[v]], color="#94A3B8", lw=0.8, zorder=5)
    ax.scatter(gx2, gy1, c=[0.95, 0.12, 0.88, 0.18, 0.90, 0.10, 0.78], cmap="RdYlBu_r", vmin=0, vmax=1, s=44, edgecolors="#B91C1C", linewidths=0.7, zorder=6)
    ax.text(6.57, 3.74, "Low EPS (Q1: Noise)", ha="center", va="center", fontsize=6.6, color="#B91C1C", fontweight="bold", zorder=6)

    ax.add_patch(FancyBboxPatch((4.04, 1.40), 3.24, 2.08, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#99D5CF", lw=1.0, zorder=4))
    ax.text(5.66, 3.34, "Straight-Through Gradient Valve", ha="center", va="center", fontsize=7.8, fontweight="bold", color=P_INK, zorder=6)

    ax.add_patch(FancyBboxPatch((4.16, 2.28), 1.05, 0.72, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#E6F4F1", edgecolor=P_TEAL, lw=1.2, zorder=5))
    ax.text(4.685, 2.72, "Shared", ha="center", va="center", fontsize=7.4, fontweight="bold", color=P_TEAL, zorder=6)
    ax.text(4.685, 2.48, "Encoder $z_i$", ha="center", va="center", fontsize=7.2, color=P_INK, zorder=6)
    ax.text(4.685, 2.13, "(SpatialGAT /\nTransformer)", ha="center", va="top", fontsize=6.2, color=P_MUTED, zorder=6)

    ax.add_patch(FancyBboxPatch((6.10, 2.74), 1.06, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#DCFCE7", edgecolor="#15803D", lw=1.1, zorder=5))
    ax.text(6.63, 2.95, r"Q4 Head ($a_g\!\approx\!1$)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#166534", zorder=6)
    ax.annotate("", xy=(6.08, 2.98), xytext=(5.24, 2.78), arrowprops=dict(arrowstyle="<->,head_width=0.18,head_length=0.25", lw=1.6, color="#15803D"), zorder=6)
    ax.text(5.64, 3.04, "Grad OK", ha="center", va="center", fontsize=6.2, color="#15803D", fontweight="bold", zorder=6)

    ax.add_patch(FancyBboxPatch((6.10, 2.18), 1.06, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#FEE2E2", edgecolor="#B91C1C", lw=1.1, zorder=5))
    ax.text(6.63, 2.39, r"Q1 Head ($a_g\!=\!0$)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#991B1B", zorder=6)
    ax.annotate("", xy=(6.08, 2.42), xytext=(5.24, 2.52), arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.24", lw=1.1, ls="--", color="#B91C1C"), zorder=6)
    ax.add_patch(mpatches.Circle((5.67, 2.47), 0.12, facecolor="#B91C1C", edgecolor="white", lw=0.8, zorder=7))
    ax.text(5.67, 2.47, "×", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=8)
    ax.text(5.67, 2.26, r"$\mathrm{sg}(z_i)$", ha="center", va="center", fontsize=6.5, color="#991B1B", fontweight="bold", zorder=7)

    ax.add_patch(FancyBboxPatch((6.10, 1.66), 1.06, 0.38, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#FEF3C7", edgecolor="#D97706", lw=1.0, zorder=5))
    ax.text(6.63, 1.85, r"Aleatoric $\hat{\sigma}_{\mathrm{ale}}$", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#92400E", zorder=6)
    ax.annotate("", xy=(6.08, 1.85), xytext=(5.24, 2.32), arrowprops=dict(arrowstyle="->,head_width=0.14,head_length=0.22", lw=1.1, ls=":", color="#B45309"), zorder=6)

    ax.text(5.66, 1.50, r"$\hat{\mu}_{i,g} = a_g f_g(z_i) + (1\!-\!a_g) f_g(\mathrm{sg}(z_i))$", ha="center", va="center", fontsize=7.3, color=P_INK, zorder=6)

    # Stage (c): 2D Frozen Pathology OOD Manifold + Zero-Shrinkage Risk Fusion
    ax.add_patch(FancyBboxPatch((8.08, 3.36), 3.09, 1.58, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#F2B8A9", lw=1.0, zorder=4))
    ax.text(9.625, 4.82, r"Frozen Pathology Manifold (Excess OOD $\Delta_{\mathrm{OOD}}$)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=P_CORAL, zorder=6)

    ax.add_patch(mpatches.Ellipse((8.95, 4.02), 1.25, 0.82, angle=18, facecolor="#DBEAFE", edgecolor="#3B82F6", lw=1.0, ls="--", alpha=0.65, zorder=5))
    ax.scatter(8.95 + rng.normal(0, 0.22, 16), 4.02 + rng.normal(0, 0.14, 16), s=16, color="#1D4ED8", alpha=0.75, zorder=6)
    ax.text(8.85, 3.50, r"Train / $X_{\mathrm{cal}}$ Manifold", ha="center", va="center", fontsize=6.3, color="#1D4ED8", fontweight="bold", zorder=6)

    ood_x, ood_y = 10.65, 4.38
    ax.scatter([ood_x], [ood_y], marker="*", s=130, color="#DC2626", edgecolors="white", linewidths=0.5, zorder=7)
    ax.annotate("", xy=(ood_x - 0.10, ood_y - 0.04), xytext=(9.48, 4.12), arrowprops=dict(arrowstyle="<->,head_width=0.18,head_length=0.24", lw=1.4, ls="--", color="#DC2626"), zorder=7)
    ax.text(10.05, 4.44, r"$\Delta_{\mathrm{OOD}}\!\geq\!0$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#DC2626", zorder=7)
    ax.text(10.62, 3.92, "Shifted Organ\n/ Platform", ha="center", va="center", fontsize=6.3, color="#991B1B", fontweight="bold", zorder=6)

    ax.add_patch(FancyBboxPatch((8.08, 1.40), 3.09, 1.82, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#F2B8A9", lw=1.0, zorder=4))
    ax.text(9.625, 3.08, "Inner-Fold Risk & Zero-Shrinkage OOD", ha="center", va="center", fontsize=7.3, fontweight="bold", color=P_INK, zorder=6)

    sigs = [
        (r"1. Detached Aleatoric $\tilde{\sigma}_{\mathrm{ale}}$", "#FEF3C7", "#92400E"),
        (r"2. Local Neighbor Disp. $\tilde{v}_{\mathrm{morph}}$", "#E0F2FE", "#075985"),
        (r"3. Signed Gene-EPS Prior $r_g^{\mathrm{gene}}$", "#E6F4F1", "#0F766E"),
        (r"4. Excess OOD $(1+\gamma\log(1+\Delta))$", "#FEE2E2", "#991B1B"),
    ]
    for i, (slbl, sfc, stc) in enumerate(sigs):
        sy = 2.70 - i * 0.31
        ax.add_patch(FancyBboxPatch((8.18, sy), 1.98, 0.24, boxstyle="round,pad=0.01,rounding_size=0.05", facecolor=sfc, edgecolor="none", zorder=5))
        ax.text(8.24, sy + 0.12, slbl, ha="left", va="center", fontsize=6.3, color=stc, fontweight="bold", zorder=6)
        ax.plot([10.18, 10.46], [sy + 0.12, 2.34], color="#94A3B8", lw=0.9, zorder=5)

    ax.add_patch(FancyBboxPatch((10.46, 2.02), 0.62, 0.64, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor=P_CORAL, edgecolor="none", zorder=6))
    ax.text(10.77, 2.42, r"$\hat{s}_{i,g}$", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold", zorder=7)
    ax.text(10.77, 2.16, "safe scale", ha="center", va="center", fontsize=5.8, color="#FDE8E3", zorder=7)
    ax.text(9.625, 1.52, "Fitted inside outer-train (0 cal labels)", ha="center", va="center", fontsize=6.5, color=P_MUTED, zorder=6)

    # Stage (d): Soft-RBF Conformal Band Plot + 3 Output Badges
    ax.add_patch(FancyBboxPatch((11.96, 3.16), 2.85, 1.78, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="white", edgecolor="#C5B9E0", lw=1.0, zorder=4))
    ax.text(13.385, 4.82, "Soft-RBF Morphology Conformal Band", ha="center", va="center", fontsize=7.2, fontweight="bold", color=P_PURP, zorder=6)

    cp_ax = fig.add_axes([0.798, 0.568, 0.172, 0.178])
    xs = np.linspace(0, 10, 45)
    mu_line = 1.8 + 0.45 * np.sin(xs * 0.7)
    half_w = 0.28 + 0.045 * np.exp(0.32 * (xs - 2.5))
    cp_ax.fill_between(xs, mu_line - half_w, mu_line + half_w, color="#8B5CF6", alpha=0.25)
    cp_ax.plot(xs, mu_line, color=P_PURP, lw=1.6)
    obs_idx = np.linspace(2, 42, 11).astype(int)
    obs_y = mu_line[obs_idx] + rng.uniform(-0.75, 0.75, len(obs_idx)) * half_w[obs_idx]
    cp_ax.scatter(xs[obs_idx], obs_y, s=14, color="#0F766E", edgecolors="white", linewidths=0.4, zorder=5)
    cp_ax.axvline(6.2, color="#DC2626", ls=":", lw=1.0)
    cp_ax.text(2.8, 0.65, "In-Dist.\n(Sharp)", ha="center", va="center", fontsize=6.0, color=P_PURP, fontweight="bold")
    cp_ax.text(8.1, 0.65, "OOD Shift\n(Safe Wide)", ha="center", va="center", fontsize=6.0, color="#DC2626", fontweight="bold")
    cp_ax.set_xlim(0, 10); cp_ax.set_ylim(0.2, 3.8); cp_ax.set_xticks([]); cp_ax.set_yticks([])
    cp_ax.set_ylabel("Expr.", fontsize=6.4, color=P_MUTED, labelpad=2)
    for sp in ("top", "right"):
        cp_ax.spines[sp].set_visible(False)

    ax.text(13.385, 3.31, r"$\mathcal{C}_{1-\alpha}(i,g)=\hat{\mu}_{i,g}\pm (\tilde{w}_i^\top q_{\cdot,g})\hat{s}_{i,g}$",
            ha="center", va="center", fontsize=6.9, color=P_INK, fontweight="bold", zorder=6)

    outs = [
        ("22/25 Donors Gain (EPS-50)", "Holm P = 0.0214 · 4/4 Cohorts (65 ep.)", P_PURP),
        (r"5.6$\times$ Spot Error Ranking", "Breast->CRC 92.9% · Ext. 81.9%", P_CORAL),
        ("Downstream DE Precision", "FDP 58.5% -> 50.0% (20 slides)", P_TEAL),
    ]
    for i, (ot, osb, oc) in enumerate(outs):
        oy = 2.58 - i * 0.54
        ax.add_patch(FancyBboxPatch((11.96, oy), 2.85, 0.44, boxstyle="round,pad=0.02,rounding_size=0.07", facecolor="white", edgecolor=oc, lw=1.1, zorder=5))
        ax.add_patch(mpatches.Rectangle((11.98, oy + 0.04), 0.09, 0.36, facecolor=oc, edgecolor="none", zorder=6))
        ax.text(12.16, oy + 0.29, ot, ha="left", va="center", fontsize=7.0, fontweight="bold", color=oc, zorder=6)
        ax.text(12.16, oy + 0.12, osb, ha="left", va="center", fontsize=6.3, color=P_MUTED, zorder=6)

    # Bottom 5-Cohort Benchmark Bar
    ax.add_patch(FancyBboxPatch((0.22, 0.16), 14.76, 0.88, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor="#F8FAFC", edgecolor=P_BORDER, lw=1.1, zorder=2))
    ax.text(7.60, 0.88,
            "5 Multi-Organ / Multi-Platform Cohorts  ·  65 Whole-Slide Sections  ·  29 Cancer Patients  ·  52,017 Spots  ·  20 Pathologist-Annotated Slides",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=P_INK, zorder=4)
    cohorts_bar = [
        ("HER2ST (Breast ST)", "8 pts · 36 slides · 13,620 spots", P_NAVY),
        ("cSCC (Skin ST)", "4 pts · 12 slides · 8,671 spots", P_TEAL),
        ("Wu2021 (Breast Visium)", "6 pts · 6 slides · 15,601 spots", P_CORAL),
        ("Valdeolivas2024 (CRC Vis.)", "7 pts · 7 slides · 10,544 spots", "#B45309"),
        ("GSE243022 (Ext. Breast)", "4 pts · 4 slides · 3,581 spots", P_PURP),
    ]
    cw, gap, start_x = 2.75, 0.17, 0.36
    for i, (ct, csb, ccol) in enumerate(cohorts_bar):
        cx = start_x + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((cx, 0.24), cw, 0.48, boxstyle="round,pad=0.01,rounding_size=0.07", facecolor="white", edgecolor=ccol, lw=1.0, zorder=4))
        ax.text(cx + cw / 2, 0.56, ct, ha="center", va="center", fontsize=6.9, fontweight="bold", color=ccol, zorder=5)
        ax.text(cx + cw / 2, 0.36, csb, ha="center", va="center", fontsize=6.2, color=P_MUTED, zorder=5)

    fig.savefig(FIG_OUT / "Fig1_overview.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_OUT / "Fig1_overview.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig2_gating():
    sc = pd.read_csv(R / "scores.csv")
    bud = pd.read_csv(R / "budget.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55), dpi=300, facecolor="white",
                             gridspec_kw={"width_ratios": [1.05, 1.25, 0.95]})

    # Panel a: 25-patient paired delta on EPS-50 (3k HVGs)
    ax = axes[0]
    s3 = sc[(sc["n"] == 3000) & (sc["method"].isin(["uniform", "gate"]))].groupby(
        ["cohort", "patient", "method"]
    )["eps50"].mean().unstack()
    s3["delta"] = s3["gate"] - s3["uniform"]
    cohorts = ["her2st", "cscc", "visium_brca", "visium_crc"]
    clabels = ["HER2ST\n(n=8)", "cSCC\n(n=4)", "BRCA Vis.\n(n=6)", "CRC Vis.\n(n=7)"]
    ccols = [NAVY, CORAL, TEAL, PURP]
    rng = np.random.default_rng(7)
    ax.axvline(0, color="#64748B", ls="--", lw=1.0, zorder=1)
    for idx, (c, col) in enumerate(zip(cohorts, ccols)):
        vals = s3.loc[c, "delta"].values
        y = np.full(len(vals), idx) + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(vals, y, s=26, color=col, alpha=0.85, edgecolors="white", lw=0.4, zorder=3)
        ax.scatter([vals.mean()], [idx], s=52, marker="D", color="#0F172A", zorder=4)
    ax.set_yticks(range(4))
    ax.set_yticklabels(clabels)
    ax.invert_yaxis()
    ax.set_xlabel("Gated - Uniform EPS-50 Pearson r")
    ax.set_title("a | 25-Donor Paired Gains (3k HVGs)\n22/25 positive, Holm P = 0.0214")
    ax.grid(axis="x", alpha=0.22)

    # Panel b: 7-Method MTL & Negative Controls (1k HVGs, 25 patients)
    ax = axes[1]
    s1 = sc[sc["n"] == 1000].groupby(["cohort", "patient", "method"])[["eps50", "Q4", "Q1"]].mean().groupby("method").mean()
    order = ["gate", "weighted", "uniform", "PCGrad", "GradNorm", "random", "shuffle"]
    names = ["PA-ConST\n(Gate)", "Loss\nWeight", "Uniform", "PCGrad", "GradNorm", "Random\nGate", "Shuffled\nEPS"]
    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, [s1.loc[m, "eps50"] for m in order], w, label="EPS-50 (prospective)", color=TEAL, edgecolor="white")
    b2 = ax.bar(x + w / 2, [s1.loc[m, "Q1"] for m in order], w, label="Q1 (head preservation)", color="#94A3B8", edgecolor="white")
    b1[0].set_color(NAVY)
    b2[1].set_color(CORAL)
    ax.annotate("Q1 collapse\n(0.0009)", xy=(1 + w / 2, 0.005), xytext=(1 + w / 2, 0.154),
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=CORAL,
                arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.95, shrinkA=2, shrinkB=2))
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.0)
    ax.set_ylim(0, 0.195)
    ax.set_ylabel("25-Donor Mean Pearson r")
    ax.set_title("b | Multi-Task & Negative Controls (1k HVGs)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.22)

    # Panel c: Full-capacity 65-epoch regime (4/4 cohorts improve on EPS-50)
    ax = axes[2]
    bg = bud.groupby(["cohort", "method"])["eps50"].mean().unstack()
    x = np.arange(4)
    w = 0.34
    ax.bar(x - w / 2, [bg.loc[c, "uniform"] for c in cohorts], w, label="Uniform (65 ep.)", color="#94A3B8")
    ax.bar(x + w / 2, [bg.loc[c, "hybrid_stop"] for c in cohorts], w, label="PA-ConST (65 ep.)", color=NAVY)
    ax.axhline(0, color="#64748B", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["HER2ST", "cSCC", "BRCA\nVis.", "CRC\nVis."], fontsize=7.5)
    ax.set_ylim(-0.02, 0.295)
    ax.set_ylabel("Prospective EPS-50 Pearson r")
    ax.set_title("c | 65-Epoch Regime (4/4 Cohorts)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_OUT / "Fig2_gating_benchmark.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_OUT / "Fig2_gating_benchmark.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig3_calibration():
    di = pd.read_csv(R / "fused_intervals.csv")
    dt = pd.read_csv(R / "fused_transfer.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5), dpi=300, facecolor="white",
                             gridspec_kw={"width_ratios": [0.95, 1.15, 1.15]})

    # Panel a: Multi-alpha coverage across 25 patients
    ax = axes[0]
    levels = [0.70, 0.80, 0.90, 0.95]
    ax.plot(levels, levels, "--", color="#64748B", lw=1.0, label="Nominal target")
    for m, col, mk in [
        ("PA-ConST (LocalCP)", NAVY, "o"),
        ("SplitCP (Gated)", TEAL, "s"),
        ("Gaussian NLL", CORAL, "^"),
    ]:
        sub = di[di["method"] == m].groupby("level")["coverage"].mean()
        ax.plot(levels, [sub.loc[l] for l in levels], marker=mk, lw=1.8, ms=5, color=col, label=m)
    ax.set_xlabel("Nominal target coverage (1 - alpha)")
    ax.set_ylabel("Empirical 25-donor coverage")
    ax.set_title("a | Multi-alpha Calibration (25 Donors)")
    ax.set_xlim(0.68, 0.97)
    ax.set_ylim(0.60, 0.98)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.22)

    # Panel b: Coverage across all 4 domain shifts
    ax = axes[1]
    shifts = ["Breast->Skin ST", "ST->Visium Breast", "Breast->CRC Visium", "External Breast (GSE243022)"]
    slabels = ["Breast->\nSkin ST", "ST->Visium\nBreast", "Breast->\nCRC Vis.", "External\nBreast (n=4)"]
    piv = dt.groupby(["shift", "method"])["coverage"].mean().unstack()
    x = np.arange(4)
    w = 0.25
    ax.axhline(0.90, color="#64748B", ls="--", lw=1.0)
    for i, (m, col) in enumerate([("Gaussian NLL", CORAL), ("SplitCP", "#94A3B8"), ("PA-ConST (LocalCP)", NAVY)]):
        vals = [piv.loc[s, m] for s in shifts]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=col, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=7.2)
    ax.set_ylim(0.65, 1.13)
    ax.set_ylabel("Empirical Coverage (Target 90%)")
    ax.set_title("b | Zero-Shrinkage OOD Shift Coverage")
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=6.5, columnspacing=0.8, handletextpad=0.4)
    ax.grid(axis="y", alpha=0.22)

    # Panel c: Spot-level mean-controlled partial error correlation (Internal + Shifts)
    ax = axes[2]
    i90 = di[di["level"] == 0.90].groupby("method")["partial"].mean()
    tpart = dt.groupby(["shift", "method"])["partial"].mean().unstack()
    cats = ["Internal\n(25 pts)", "Breast->\nCRC Vis.", "External\nBreast", "Breast->\nSkin ST"]
    pa_vals = [i90["PA-ConST (LocalCP)"], tpart.loc["Breast->CRC Visium", "PA-ConST (LocalCP)"],
               tpart.loc["External Breast (GSE243022)", "PA-ConST (LocalCP)"], tpart.loc["Breast->Skin ST", "PA-ConST (LocalCP)"]]
    nll_vals = [i90["Gaussian NLL"], tpart.loc["Breast->CRC Visium", "Gaussian NLL"],
                tpart.loc["External Breast (GSE243022)", "Gaussian NLL"], tpart.loc["Breast->Skin ST", "Gaussian NLL"]]
    x = np.arange(4)
    w = 0.34
    ax.axhline(0, color="#64748B", lw=0.9)
    ax.bar(x - w / 2, nll_vals, w, label="Gaussian NLL", color=CORAL, edgecolor="white")
    ax.bar(x + w / 2, pa_vals, w, label="PA-ConST (LocalCP)", color=NAVY, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylim(-0.045, 0.195)
    ax.set_ylabel("Mean-Controlled Partial SCC")
    ax.set_title("c | Per-Spot Error Ranking (Controlling Mean)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(FIG_OUT / "Fig3_calibration_shifts.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_OUT / "Fig3_calibration_shifts.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig4_discovery():
    df = pd.read_csv(R / "discovery.csv")
    sp = df[(df["family"] == "spot") & ((df["filter"] == "All") | (df["keep"] == 250))]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.0), dpi=300, facecolor="white")
    cohorts = [("her2st", "HER2ST (n=8)", NAVY), ("visium_brca", "BRCA Visium (n=6)", TEAL), ("visium_crc", "CRC Visium (n=6)", PURP)]
    order = ["All", "EPS", "Joint"]
    x = np.arange(3)
    for ax, metric, title, ylabel in [
        (axes[0], "fdp", "a | Empirical False Discovery Prop. (Lower Better)", "Empirical FDP"),
        (axes[1], "precision", "b | Tumor-vs-Non-Tumor DE Precision (Higher Better)", "DE Precision"),
        (axes[2], "recall", "c | Fixed-Reference Recall Trade-off", "DE Recall (All-1k Ref.)"),
    ]:
        for c, lab, col in cohorts:
            sub = sp[sp["cohort"] == c].groupby("filter")[metric].mean()
            ax.plot(x, [sub.loc[k] for k in order], marker="o", lw=1.9, ms=5.5, color=col, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(["All 1k", "Top-25%\nEPS", "Top-25%\nJoint"])
        ax.set_ylim(0.10, 0.92)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.4)
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.2)
    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_OUT / "Fig4_discovery.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_OUT / "Fig4_discovery.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_overview()
    make_fig2_gating()
    make_fig3_calibration()
    make_fig4_discovery()
    shutil.copy2(R / "figures" / "crc.pdf", FIG_OUT / "Fig5_crc_spatial.pdf")
    print("[SAVED ALL 5 FUSED FIGURES IN]", FIG_OUT)
