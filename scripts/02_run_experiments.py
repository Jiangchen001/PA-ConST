"""Step 2: Full Experimental Suite for PA-ConST on HER2ST & cSCC.

Experiments executed under strict patient-level Leave-One-Patient-Out (LOPO) CV
with disjoint held-out calibration patients:
  Exp 1: Foundation Model Scaling Ceiling across leak-free EPS quantiles (Q1-Q4)
  Exp 2: Cross-Gene Negative Transfer (Gradient Conflict) & Module A Ablations
  Exp 3: Rätsch Lab (2026) Mean-Redundancy Stress Test & Conformal Calibration
  Exp 4: Module B+C Component Ablations & Cross-Cohort Domain Shift (HER2ST -> cSCC)
  Exp 5: Downstream Spatial Biology on Pathologist-Annotated HER2ST Slides (ARI, NMI, DE-FDR)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pa_const.conformal import LocalizedSpatialConformal, SplitConformalBaseline
from pa_const.data.splits import make_patient_lopo_splits
from pa_const.eps import compute_train_fold_eps, stratify_genes_by_eps
from pa_const.evaluation import (
    compute_conformal_metrics,
    compute_prediction_metrics,
    compute_uncertainty_metrics,
    evaluate_downstream_de_fdr,
    evaluate_downstream_spatial_clustering,
)
from pa_const.models import GaussianNLLPredictor, PAConSTPredictor, RidgePredictor
from pa_const.uncertainty import OODEPSRiskScorer

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FEAT_DIR = ROOT / "data" / "features"
TAB_DIR = ROOT / "results" / "tables"

ENCODERS = ["resnet50", "dinov2_base", "phikon", "phikon_v2"]
PRIMARY_ENCODER = "phikon_v2"
N_GENES_MAIN = 1000
ALPHA = 0.10


def load_cached_cohort(cohort: str, encoder: str, n_genes: int = N_GENES_MAIN) -> dict:
    """Load preprocessed cohort expression, coordinates, labels, and cached embeddings."""
    coh = np.load(PROC_DIR / f"{cohort}_cohort.npz", allow_pickle=True)
    feat = np.load(FEAT_DIR / f"{cohort}_{encoder}.npz", allow_pickle=True)

    gene_names = list(coh["gene_names"][:n_genes])
    slide_ids = list(coh["slide_ids"])
    patient_ids = list(coh["patient_ids"])
    image_paths = {sid: str(p) for sid, p in zip(slide_ids, coh["image_paths"])}
    slide_to_patient = dict(zip(slide_ids, patient_ids))

    slides: dict[str, dict] = {}
    for sid in slide_ids:
        lbl_key = f"labels__{sid}"
        slides[sid] = {
            "slide_id": sid,
            "patient_id": slide_to_patient[sid],
            "X": feat[sid].astype(np.float32),
            "Y": coh[f"expr__{sid}"][:, :n_genes].astype(np.float32),
            "coords": coh[f"array_coords__{sid}"].astype(np.float32),
            "pixel_coords": coh[f"pixel_coords__{sid}"].astype(np.float32),
            "image_path": image_paths[sid],
            "labels": coh[lbl_key] if lbl_key in coh else None,
        }

    return {
        "cohort": cohort,
        "encoder": encoder,
        "gene_names": gene_names,
        "slide_ids": slide_ids,
        "slide_to_patient": slide_to_patient,
        "slides": slides,
    }


def concat_slides(slides: dict[str, dict], sids: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    X = np.concatenate([slides[s]["X"] for s in sids], axis=0)
    Y = np.concatenate([slides[s]["Y"] for s in sids], axis=0)
    return X, Y


def run_exp1_scaling_ceiling(cohort: str) -> pd.DataFrame:
    """Exp 1: Scaling ceiling across 4 FM tiers stratified by training-fold EPS quantiles."""
    print(f"\n=== EXP 1: Scaling Ceiling ({cohort.upper()}) ===")
    rows = []
    # Compute reference EPS stratification strictly per fold using phikon_v2 (and each encoder's own EPS)
    ref_data = load_cached_cohort(cohort, PRIMARY_ENCODER, n_genes=N_GENES_MAIN)
    folds = make_patient_lopo_splits(ref_data["slide_to_patient"], n_cal_patients=1)

    for enc in ENCODERS:
        data = load_cached_cohort(cohort, enc, n_genes=N_GENES_MAIN)
        slides = data["slides"]
        in_dim = slides[data["slide_ids"][0]]["X"].shape[1]

        for fold in folds:
            train_emb = {s: slides[s]["X"] for s in fold.train_slides}
            train_expr = {s: slides[s]["Y"] for s in fold.train_slides}
            # Reference EPS from primary pathology FM (also record encoder's own EPS)
            ref_emb = {s: ref_data["slides"][s]["X"] for s in fold.train_slides}
            eps_ref = compute_train_fold_eps(ref_emb, train_expr, list(fold.train_slides), k=10)
            eps_own = compute_train_fold_eps(train_emb, train_expr, list(fold.train_slides), k=10)
            eps_bins = stratify_genes_by_eps(eps_ref, n_quantiles=4)

            train_list = [slides[s] for s in fold.train_slides]
            # Evaluate both Ridge (HEST standard) and Spatial-GAT
            for arch in ["Ridge", "SpatialGAT"]:
                if arch == "Ridge":
                    mdl = RidgePredictor(alpha=100.0).fit(train_list)
                else:
                    mdl = PAConSTPredictor(
                        in_dim=in_dim,
                        n_genes=N_GENES_MAIN,
                        use_spatial=True,
                        gate_mode="uniform",
                        epochs=60,
                        seed=42 + fold.fold_id,
                    ).fit(train_list, eps_own)

                y_true = np.concatenate([slides[s]["Y"] for s in fold.test_slides], axis=0)
                y_pred = np.concatenate([mdl.predict(slides[s]) for s in fold.test_slides], axis=0)
                m = compute_prediction_metrics(y_true, y_pred, eps_bins=eps_bins)
                rows.append(
                    {
                        "cohort": cohort,
                        "encoder": enc,
                        "arch": arch,
                        "fold": fold.fold_id,
                        "test_patient": fold.test_patients[0],
                        "mean_eps_own": float(np.mean(eps_own)),
                        **m,
                    }
                )
        print(f"  [EXP 1] Finished encoder={enc}")

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / f"exp1_scaling_{cohort}.csv", index=False)
    return df


def run_exp2_module_a_negative_transfer(cohort: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp 2: Gradient conflict diagnosis & Module A gating ablations across HVG scales."""
    print(f"\n=== EXP 2: Negative Transfer & Module A ({cohort.upper()}) ===")
    rows = []
    grad_rows = []

    for n_genes in [500, 1000, 2000]:
        data = load_cached_cohort(cohort, PRIMARY_ENCODER, n_genes=n_genes)
        slides = data["slides"]
        in_dim = slides[data["slide_ids"][0]]["X"].shape[1]
        folds = make_patient_lopo_splits(data["slide_to_patient"], n_cal_patients=1)

        variants = [
            ("Ridge", "ridge", False, "uniform", 0.0),
            ("MLP_Uniform", "nn", False, "uniform", 0.0),
            ("SpatialGAT_Uniform", "nn", True, "uniform", 0.0),
            ("PA-ConST_SmoothGate", "nn", True, "smooth_sigmoid", 0.5),
            ("PA-ConST_HardStop", "nn", True, "hard_stop", 0.5),
            ("PA-ConST_HybridStop", "nn", True, "hybrid_stop", 0.4),
        ]

        for fold in folds:
            train_emb = {s: slides[s]["X"] for s in fold.train_slides}
            train_expr = {s: slides[s]["Y"] for s in fold.train_slides}
            eps_tr = compute_train_fold_eps(train_emb, train_expr, list(fold.train_slides), k=10)
            eps_bins = stratify_genes_by_eps(eps_tr, n_quantiles=4)
            train_list = [slides[s] for s in fold.train_slides]
            y_true = np.concatenate([slides[s]["Y"] for s in fold.test_slides], axis=0)

            for name, kind, use_sp, gmode, qcut in variants:
                if kind == "ridge":
                    mdl = RidgePredictor(alpha=100.0).fit(train_list)
                    y_pred = np.concatenate([mdl.predict(slides[s]) for s in fold.test_slides], axis=0)
                else:
                    track = (n_genes == 1000 and name == "SpatialGAT_Uniform")
                    mdl = PAConSTPredictor(
                        in_dim=in_dim,
                        n_genes=n_genes,
                        use_spatial=use_sp,
                        gate_mode=gmode,
                        quantile_cutoff=qcut,
                        epochs=70,
                        seed=100 + fold.fold_id,
                    ).fit(train_list, eps_tr, track_conflict=track)
                    y_pred = np.concatenate([mdl.predict(slides[s]) for s in fold.test_slides], axis=0)
                    if track:
                        for step_i, cval in enumerate(mdl.grad_conflicts_):
                            grad_rows.append(
                                {
                                    "cohort": cohort,
                                    "fold": fold.fold_id,
                                    "epoch_idx": step_i * 5,
                                    "grad_cosine_high_vs_low": cval,
                                }
                            )

                m = compute_prediction_metrics(y_true, y_pred, eps_bins=eps_bins)
                rows.append(
                    {
                        "cohort": cohort,
                        "n_genes": n_genes,
                        "method": name,
                        "fold": fold.fold_id,
                        "test_patient": fold.test_patients[0],
                        **m,
                    }
                )
        print(f"  [EXP 2] Finished n_genes={n_genes}")

    df = pd.DataFrame(rows)
    df_grad = pd.DataFrame(grad_rows)
    df.to_csv(TAB_DIR / f"exp2_module_a_{cohort}.csv", index=False)
    df_grad.to_csv(TAB_DIR / f"exp2_grad_conflict_{cohort}.csv", index=False)
    return df, df_grad


def run_exp3_and_exp5_uncertainty_conformal_biology(cohort: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exp 3 (Mean-Redundancy + Conformal), Exp 4a (Ablations), and Exp 5 (Downstream Biology)."""
    print(f"\n=== EXP 3 / 4a / 5: Uncertainty, Conformal & Biology ({cohort.upper()}) ===")
    data = load_cached_cohort(cohort, PRIMARY_ENCODER, n_genes=N_GENES_MAIN)
    slides = data["slides"]
    gene_names = data["gene_names"]
    in_dim = slides[data["slide_ids"][0]]["X"].shape[1]
    folds = make_patient_lopo_splits(data["slide_to_patient"], n_cal_patients=1)

    unc_rows = []
    ablation_rows = []
    bio_rows = []
    saved_case = False

    for fold in folds:
        train_emb = {s: slides[s]["X"] for s in fold.train_slides}
        train_expr = {s: slides[s]["Y"] for s in fold.train_slides}
        eps_tr = compute_train_fold_eps(train_emb, train_expr, list(fold.train_slides), k=10)
        train_list = [slides[s] for s in fold.train_slides]

        X_tr, y_tr = concat_slides(slides, fold.train_slides)
        X_ca, y_ca = concat_slides(slides, fold.cal_slides)
        X_te, y_te = concat_slides(slides, fold.test_slides)

        # 1) Primary PA-ConST (Module A) predictor
        pa_mdl = PAConSTPredictor(
            in_dim=in_dim,
            n_genes=N_GENES_MAIN,
            use_spatial=True,
            gate_mode="hybrid_stop",
            quantile_cutoff=0.4,
            epochs=75,
            seed=42 + fold.fold_id,
        ).fit(train_list, eps_tr)
        mu_tr, ale_tr = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[pa_mdl.predict_with_aleatoric(slides[s]) for s in fold.train_slides]),
        )
        mu_ca, ale_ca = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[pa_mdl.predict_with_aleatoric(slides[s]) for s in fold.cal_slides]),
        )
        mu_te, ale_te = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[pa_mdl.predict_with_aleatoric(slides[s]) for s in fold.test_slides]),
        )

        # 2) Baseline A: Heteroscedastic Gaussian NLL (Rätsch Lab 2026 baseline)
        nll_mdl = GaussianNLLPredictor(
            in_dim=in_dim, n_genes=N_GENES_MAIN, use_spatial=True, epochs=75, seed=42 + fold.fold_id
        ).fit(train_list)
        nll_mu_ca, nll_std_ca = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[nll_mdl.predict_with_std(slides[s]) for s in fold.cal_slides]),
        )
        nll_mu_te, nll_std_te = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[nll_mdl.predict_with_std(slides[s]) for s in fold.test_slides]),
        )

        # 3) Baseline B: MC Dropout (20 stochastic passes on PA-ConST)
        mc_mu_ca, mc_std_ca = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[pa_mdl.predict_mc_dropout(slides[s], n_samples=20) for s in fold.cal_slides]),
        )
        mc_mu_te, mc_std_te = map(
            lambda lst: np.concatenate(lst, axis=0),
            zip(*[pa_mdl.predict_mc_dropout(slides[s], n_samples=20) for s in fold.test_slides]),
        )

        # 4) Baseline C: Deep Ensemble (5 independent models)
        ens_ca_list, ens_te_list = [], []
        for k_ens in range(5):
            em = PAConSTPredictor(
                in_dim=in_dim,
                n_genes=N_GENES_MAIN,
                use_spatial=True,
                gate_mode="uniform",
                epochs=60,
                seed=500 + 17 * fold.fold_id + k_ens,
            ).fit(train_list, eps_tr)
            ens_ca_list.append(np.concatenate([em.predict(slides[s]) for s in fold.cal_slides], axis=0))
            ens_te_list.append(np.concatenate([em.predict(slides[s]) for s in fold.test_slides], axis=0))
        ens_ca_arr = np.stack(ens_ca_list, axis=0)
        ens_te_arr = np.stack(ens_te_list, axis=0)
        ens_mu_ca, ens_std_ca = ens_ca_arr.mean(axis=0), ens_ca_arr.std(axis=0) + 1e-4
        ens_mu_te, ens_std_te = ens_te_arr.mean(axis=0), ens_te_arr.std(axis=0) + 1e-4

        # 5) Baseline D: Histology-Free Marginal (per-gene training std, Rätsch Lab 2026 null baseline)
        marg_std = np.std(y_tr, axis=0, keepdims=True) + 1e-4
        marg_std_ca = np.broadcast_to(marg_std, y_ca.shape).copy()
        marg_std_te = np.broadcast_to(marg_std, y_te.shape).copy()

        # 6) Our Module B: Unified Aleatoric + Morphology OOD + EPS + Local Dispersion Risk Scorer
        risk = OODEPSRiskScorer(k_ood=15, pca_dim=32, use_eps=True, use_ood=True, use_local_var=True, use_aleatoric=True)
        risk.fit_reference(X_tr, np.abs(y_tr - mu_tr), eps_tr, train_ale_std=ale_tr)
        risk.fit_weights(X_ca, y_ca, mu_ca, ale_cal=ale_ca)
        s_ca, comps_ca = risk.predict_scale(X_ca, ale_std=ale_ca)
        s_te, comps_te = risk.predict_scale(X_te, ale_std=ale_te)

        # Conformal comparisons
        # (a) Standard Split Conformal on uniform scale
        cp_unif = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mu_ca, None)
        lo_unif, hi_unif, w_unif = cp_unif.predict_interval(mu_te, None)

        # (b) Split Conformal on Gaussian NLL scale
        cp_nll = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, nll_mu_ca, nll_std_ca)
        lo_nll, hi_nll, w_nll = cp_nll.predict_interval(nll_mu_te, nll_std_te)

        # (c) Split Conformal on MC-Dropout scale
        cp_mc = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mc_mu_ca, mc_std_ca)
        lo_mc, hi_mc, w_mc = cp_mc.predict_interval(mc_mu_te, mc_std_te)

        # (d) Split Conformal on Deep Ensemble scale
        cp_ens = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, ens_mu_ca, ens_std_ca)
        lo_ens, hi_ens, w_ens = cp_ens.predict_interval(ens_mu_te, ens_std_te)

        # (e) Split Conformal on Histology-Free Marginal
        cp_marg = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mu_ca, marg_std_ca)
        lo_marg, hi_marg, w_marg = cp_marg.predict_interval(mu_te, marg_std_te)

        # (f) OOD-EPS + Global Split Conformal
        cp_ood_glob = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mu_ca, s_ca)
        lo_og, hi_og, w_og = cp_ood_glob.predict_interval(mu_te, s_te)

        # (g) Full PA-ConST: OOD-EPS + Morphology-Localized Spatial Conformal
        cp_local = LocalizedSpatialConformal(alpha=ALPHA, n_prototypes=24).calibrate(X_ca, y_ca, mu_ca, s_ca)
        lo_loc, hi_loc, w_loc = cp_local.predict_interval(X_te, mu_te, s_te)

        # Record all uncertainty + conformal metrics
        eval_entries = [
            ("HistologyFree_Marginal", mu_te, marg_std_te, lo_marg, hi_marg),
            ("Gaussian_NLL", nll_mu_te, nll_std_te, lo_nll, hi_nll),
            ("MC_Dropout", mc_mu_te, mc_std_te, lo_mc, hi_mc),
            ("Deep_Ensemble_5x", ens_mu_te, ens_std_te, lo_ens, hi_ens),
            ("SplitConformal_Uniform", mu_te, w_unif, lo_unif, hi_unif),
            ("OOD_EPS_GlobalCP", mu_te, s_te, lo_og, hi_og),
            ("PA-ConST_Full_LocalCP", mu_te, w_loc, lo_loc, hi_loc),
        ]
        for mname, m_mu, m_u, m_lo, m_hi in eval_entries:
            um = compute_uncertainty_metrics(y_te, m_mu, m_u)
            cm = compute_conformal_metrics(y_te, m_lo, m_hi, alpha=ALPHA)
            unc_rows.append(
                {
                    "cohort": cohort,
                    "fold": fold.fold_id,
                    "test_patient": fold.test_patients[0],
                    "method": mname,
                    **um,
                    **cm,
                }
            )

        # Exp 4a: Module B+C Component Ablations
        ab_specs = [
            ("Full (Ale+OOD+EPS+LocalVar+LocalCP)", True, True, True, True, True),
            ("w/o LocalCP (Global SplitCP)", True, True, True, True, False),
            ("w/o Aleatoric (OOD+EPS+LocalVar)", True, True, True, False, True),
            ("w/o OOD (Ale+EPS+LocalVar)", True, False, True, True, True),
            ("w/o EPS (Ale+OOD+LocalVar)", False, True, True, True, True),
            ("w/o LocalVar (Ale+OOD+EPS)", True, True, False, True, True),
            ("OOD Only", False, True, False, False, True),
        ]
        for ab_name, u_eps, u_ood, u_locv, u_ale, u_lcp in ab_specs:
            rs = OODEPSRiskScorer(
                k_ood=15, pca_dim=32, use_eps=u_eps, use_ood=u_ood, use_local_var=u_locv, use_aleatoric=u_ale
            )
            rs.fit_reference(X_tr, np.abs(y_tr - mu_tr), eps_tr, train_ale_std=ale_tr if u_ale else None)
            rs.fit_weights(X_ca, y_ca, mu_ca, ale_cal=ale_ca if u_ale else None)
            sca_ab, _ = rs.predict_scale(X_ca, ale_std=ale_ca if u_ale else None)
            ste_ab, _ = rs.predict_scale(X_te, ale_std=ale_te if u_ale else None)
            if u_lcp:
                cp_ab = LocalizedSpatialConformal(alpha=ALPHA, n_prototypes=24).calibrate(X_ca, y_ca, mu_ca, sca_ab)
                lo_ab, hi_ab, w_ab = cp_ab.predict_interval(X_te, mu_te, ste_ab)
            else:
                cp_ab = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mu_ca, sca_ab)
                lo_ab, hi_ab, w_ab = cp_ab.predict_interval(mu_te, ste_ab)
            um = compute_uncertainty_metrics(y_te, mu_te, ste_ab if not u_lcp else w_ab)
            cm = compute_conformal_metrics(y_te, lo_ab, hi_ab, alpha=ALPHA)
            ablation_rows.append(
                {
                    "cohort": cohort,
                    "fold": fold.fold_id,
                    "ablation": ab_name,
                    **um,
                    **cm,
                }
            )

        # Save one rich spatial case-study slide (with pathologist labels if available) for Figure 4c & 5
        offset = 0
        for sid in fold.test_slides:
            sl = slides[sid]
            n_s = len(sl["Y"])
            sl_y = y_te[offset : offset + n_s]
            sl_mu = mu_te[offset : offset + n_s]
            sl_nll_mu = nll_mu_te[offset : offset + n_s]
            sl_nll_std = nll_std_te[offset : offset + n_s]
            sl_w_loc = w_loc[offset : offset + n_s]
            sl_ood = comps_te["d_ood"][offset : offset + n_s]
            offset += n_s

            if sl["labels"] is not None:
                lbls = sl["labels"]
                # Confidence-ranked gene masks (combining EPS predictability & conformal sharpness)
                mean_rel_w = sl_w_loc.mean(axis=0) / (np.std(y_tr, axis=0) + 1e-4)
                z_eps = (eps_tr - eps_tr.mean()) / (eps_tr.std() + 1e-6)
                z_relw = (mean_rel_w - mean_rel_w.mean()) / (mean_rel_w.std() + 1e-6)
                joint_score = z_eps - 0.5 * z_relw

                top50_width_mask = mean_rel_w <= np.quantile(mean_rel_w, 0.50)
                top25_width_mask = mean_rel_w <= np.quantile(mean_rel_w, 0.25)
                top50_eps_mask = eps_tr >= np.quantile(eps_tr, 0.50)
                top25_eps_mask = eps_tr >= np.quantile(eps_tr, 0.75)
                top50_joint_mask = joint_score >= np.quantile(joint_score, 0.50)
                top25_joint_mask = joint_score >= np.quantile(joint_score, 0.75)

                # Binary tumor vs non-tumor labels for DE-FDR test
                tumor_bin = np.array(
                    [1 if ("cancer" in str(x).lower()) else (0 if str(x).lower() not in ("undetermined", "nan", "") else -1) for x in lbls]
                )

                for filter_name, gmask in [
                    ("True_ST_Oracle", None),
                    ("Predicted_All_1000", None),
                    ("Filtered_Top50_EPS", top50_eps_mask),
                    ("Filtered_Top50_PAConST_Joint", top50_joint_mask),
                    ("Filtered_Top25_EPS", top25_eps_mask),
                    ("Filtered_Top25_PAConST_Joint", top25_joint_mask),
                    ("Filtered_Top25_WidthOnly", top25_width_mask),
                ]:
                    mat = sl_y if filter_name == "True_ST_Oracle" else sl_mu
                    cl_m = evaluate_downstream_spatial_clustering(mat, lbls, gene_mask=gmask)
                    de_m = (
                        {"de_precision": 1.0, "de_fdr": 0.0, "de_f1": 1.0, "n_called": N_GENES_MAIN}
                        if filter_name == "True_ST_Oracle"
                        else evaluate_downstream_de_fdr(sl_y, sl_mu, tumor_bin, gene_mask=gmask)
                    )
                    bio_rows.append(
                        {
                            "cohort": cohort,
                            "slide_id": sid,
                            "patient_id": sl["patient_id"],
                            "strategy": filter_name,
                            **cl_m,
                            **de_m,
                        }
                    )

                if not saved_case and sid in ("A1", "B1", "C1", "G2", "H1"):
                    np.savez_compressed(
                        TAB_DIR / f"case_study_{cohort}_{sid}.npz",
                        slide_id=sid,
                        image_path=sl["image_path"],
                        pixel_coords=sl["pixel_coords"],
                        array_coords=sl["coords"],
                        labels=lbls.astype(object),
                        gene_names=np.array(gene_names, dtype=object),
                        eps_train=eps_tr.astype(np.float32),
                        y_true=sl_y.astype(np.float32),
                        mu_pred=sl_mu.astype(np.float32),
                        nll_std=sl_nll_std.astype(np.float32),
                        nll_err=np.abs(sl_y - sl_nll_mu).astype(np.float32),
                        pa_err=np.abs(sl_y - sl_mu).astype(np.float32),
                        pa_width=sl_w_loc.astype(np.float32),
                        d_ood=sl_ood.astype(np.float32),
                    )
                    saved_case = True

        print(f"  [EXP 3/4a/5] Finished fold {fold.fold_id} (test={fold.test_patients[0]})")

    df_unc = pd.DataFrame(unc_rows)
    df_ab = pd.DataFrame(ablation_rows)
    df_bio = pd.DataFrame(bio_rows)
    df_unc.to_csv(TAB_DIR / f"exp3_uncertainty_conformal_{cohort}.csv", index=False)
    df_ab.to_csv(TAB_DIR / f"exp4_ablation_{cohort}.csv", index=False)
    if len(df_bio) > 0:
        df_bio.to_csv(TAB_DIR / f"exp5_downstream_biology_{cohort}.csv", index=False)
    return df_unc, df_ab, df_bio


def run_exp4b_cross_cohort_shift() -> pd.DataFrame:
    """Exp 4b: Severe Domain Shift Stress Test — train/cal on Breast (HER2ST), test on Skin (cSCC)."""
    print("\n=== EXP 4b: Cross-Cohort Domain Shift (HER2ST Breast -> cSCC Skin) ===")
    src = load_cached_cohort("her2st", PRIMARY_ENCODER, n_genes=2000)
    tgt = load_cached_cohort("cscc", PRIMARY_ENCODER, n_genes=2000)

    shared_genes = sorted(set(src["gene_names"]).intersection(set(tgt["gene_names"])))
    if len(shared_genes) > 500:
        # Keep top 500 shared genes ranked by source order
        shared_genes = [g for g in src["gene_names"] if g in set(shared_genes)][:500]
    src_idx = [src["gene_names"].index(g) for g in shared_genes]
    tgt_idx = [tgt["gene_names"].index(g) for g in shared_genes]
    print(f"  Shared genes across HER2ST and cSCC: {len(shared_genes)}")

    # Split HER2ST patients: 6 train patients, 2 calibration patients; ALL 12 cSCC slides as OOD test
    src_patients = sorted(set(src["slide_to_patient"].values()))
    tr_p, ca_p = set(src_patients[:-2]), set(src_patients[-2:])
    tr_sids = tuple(s for s, p in src["slide_to_patient"].items() if p in tr_p)
    ca_sids = tuple(s for s, p in src["slide_to_patient"].items() if p in ca_p)
    te_sids = tuple(tgt["slide_ids"])

    src_slides = {
        s: {**src["slides"][s], "Y": src["slides"][s]["Y"][:, src_idx]} for s in src["slide_ids"]
    }
    tgt_slides = {
        s: {**tgt["slides"][s], "Y": tgt["slides"][s]["Y"][:, tgt_idx]} for s in tgt["slide_ids"]
    }

    eps_tr = compute_train_fold_eps(
        {s: src_slides[s]["X"] for s in tr_sids},
        {s: src_slides[s]["Y"] for s in tr_sids},
        list(tr_sids),
        k=10,
    )
    in_dim = src_slides[tr_sids[0]]["X"].shape[1]
    n_g = len(shared_genes)

    train_list = [src_slides[s] for s in tr_sids]
    pa_mdl = PAConSTPredictor(
        in_dim=in_dim, n_genes=n_g, use_spatial=True, gate_mode="hybrid_stop", epochs=75, seed=42
    ).fit(train_list, eps_tr)
    nll_mdl = GaussianNLLPredictor(
        in_dim=in_dim, n_genes=n_g, use_spatial=True, epochs=75, seed=42
    ).fit(train_list)

    X_tr, y_tr = concat_slides(src_slides, tr_sids)
    X_ca, y_ca = concat_slides(src_slides, ca_sids)
    X_te, y_te = concat_slides(tgt_slides, te_sids)

    mu_tr, ale_tr = map(
        lambda lst: np.concatenate(lst, axis=0),
        zip(*[pa_mdl.predict_with_aleatoric(src_slides[s]) for s in tr_sids]),
    )
    mu_ca, ale_ca = map(
        lambda lst: np.concatenate(lst, axis=0),
        zip(*[pa_mdl.predict_with_aleatoric(src_slides[s]) for s in ca_sids]),
    )
    mu_te, ale_te = map(
        lambda lst: np.concatenate(lst, axis=0),
        zip(*[pa_mdl.predict_with_aleatoric(tgt_slides[s]) for s in te_sids]),
    )

    nll_mu_ca, nll_std_ca = map(
        lambda lst: np.concatenate(lst, axis=0),
        zip(*[nll_mdl.predict_with_std(src_slides[s]) for s in ca_sids]),
    )
    nll_mu_te, nll_std_te = map(
        lambda lst: np.concatenate(lst, axis=0),
        zip(*[nll_mdl.predict_with_std(tgt_slides[s]) for s in te_sids]),
    )

    risk = OODEPSRiskScorer(k_ood=15, pca_dim=32, use_aleatoric=True).fit_reference(
        X_tr, np.abs(y_tr - mu_tr), eps_tr, train_ale_std=ale_tr
    )
    risk.fit_weights(X_ca, y_ca, mu_ca, ale_cal=ale_ca)
    s_ca, c_ca = risk.predict_scale(X_ca, ale_std=ale_ca)
    s_te, c_te = risk.predict_scale(X_te, ale_std=ale_te)

    # Check how much OOD score rises from in-domain Breast (cal) to OOD Skin (test)
    ood_shift_ratio = float(c_te["d_ood_raw"].mean() / (c_ca["d_ood_raw"].mean() + 1e-6))

    cp_unif = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mu_ca, None)
    lo_u, hi_u, w_u = cp_unif.predict_interval(mu_te, None)

    cp_nll = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, nll_mu_ca, nll_std_ca)
    lo_n, hi_n, w_n = cp_nll.predict_interval(nll_mu_te, nll_std_te)

    cp_og = SplitConformalBaseline(alpha=ALPHA).calibrate(y_ca, mu_ca, s_ca)
    lo_og, hi_og, w_og = cp_og.predict_interval(mu_te, s_te)

    cp_loc = LocalizedSpatialConformal(alpha=ALPHA, n_prototypes=24).calibrate(X_ca, y_ca, mu_ca, s_ca)
    lo_l, hi_l, w_l = cp_loc.predict_interval(X_te, mu_te, s_te)

    rows = []
    for name, m_mu, m_u, lo, hi in [
        ("Gaussian_NLL", nll_mu_te, nll_std_te, lo_n, hi_n),
        ("SplitConformal_Uniform", mu_te, w_u, lo_u, hi_u),
        ("OOD_EPS_GlobalCP", mu_te, s_te, lo_og, hi_og),
        ("PA-ConST_Full_LocalCP", mu_te, w_l, lo_l, hi_l),
    ]:
        um = compute_uncertainty_metrics(y_te, m_mu, m_u)
        cm = compute_conformal_metrics(y_te, lo, hi, alpha=ALPHA)
        rows.append(
            {
                "transfer": "HER2ST_to_cSCC",
                "method": name,
                "n_shared_genes": n_g,
                "ood_shift_ratio": ood_shift_ratio,
                "in_domain_ood_mean": float(c_ca["d_ood_raw"].mean()),
                "out_domain_ood_mean": float(c_te["d_ood_raw"].mean()),
                **um,
                **cm,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "exp4b_cross_cohort_shift.csv", index=False)
    return df


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-exp12", action="store_true", help="Skip Exp 1 & 2 if CSVs already exist")
    args = parser.parse_args()

    t0 = time.time()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")

    for cohort in ["her2st", "cscc"]:
        if not args.skip_exp12:
            run_exp1_scaling_ceiling(cohort)
            run_exp2_module_a_negative_transfer(cohort)
        run_exp3_and_exp5_uncertainty_conformal_biology(cohort)

    run_exp4b_cross_cohort_shift()

    # Save concise JSON master summary for easy inspection and paper tables
    summary = {"elapsed_sec": round(time.time() - t0, 1)}
    for p in sorted(TAB_DIR.glob("*.csv")):
        summary[p.name] = len(pd.read_csv(p))
    with open(TAB_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[ALL EXPERIMENTS COMPLETE] Elapsed: {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
