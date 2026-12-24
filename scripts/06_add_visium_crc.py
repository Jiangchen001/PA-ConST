"""Add Valdeolivas et al. (npj Precision Oncology 2024, Zenodo 7739700) Human Primary
Colorectal Cancer (CRC) 10x Visium cohort (7 patients, pathologist-annotated) into PA-ConST.

Runs:
  1. Load & verify image/coordinate bounds -> data/processed/visium_crc_cohort.npz (3,000 HVGs)
  2. Extract 4-tier FM embeddings (ResNet50, DINOv2-Base, Phikon, Phikon-v2) + collapse check
  3. Exp 1 Scaling Ceiling (exp1_scaling_visium_crc.csv)
  4. Exp 2 Gradient Conflict trajectory (exp2_grad_conflict_visium_crc.csv)
  5. Upgrade Step 3: 3-Seed Published Baselines + PA-ConST plug-ins + paired Wilcoxon tests (1k & 3k HVGs)
  6. Upgrade Step 4: Multi-alpha calibration + TISSUE + Risk Scale vs Width + CRC Pathologist Downstream
     Validation (exp5_downstream_biology_visium_crc.csv) + CRC spatial case study (case_study_visium_crc.npz)
  7. NEW Same-Platform Cross-Organ Shift: Wu2021 10x Visium Breast -> Valdeolivas2024 10x Visium CRC
     (upgrade_cross_organ_visium_shift.csv)
  8. Upgrade Step 5: Runtime & Peak GPU VRAM on Visium_CRC
Merges cleanly into existing HER2ST / cSCC / Visium_BRCA master CSV tables.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pa_const.conformal.spatial_conformal import LocalizedSpatialConformal, SplitConformalBaseline
from pa_const.data.datasets import prepare_cohort_matrices
from pa_const.data.splits import make_patient_lopo_splits
from pa_const.data.visium_loader import load_valdeolivas_crc_visium_cohort
from pa_const.encoders.extract import extract_slide_embeddings, load_encoder
from pa_const.eps.calc_eps import compute_train_fold_eps, stratify_genes_by_eps
from pa_const.evaluation.metrics import (
    compute_conformal_metrics,
    compute_prediction_metrics,
    compute_uncertainty_metrics,
    evaluate_downstream_de_fdr,
    evaluate_downstream_spatial_clustering,
)
from pa_const.models.baselines_published import TISSUELocalConformal
from pa_const.models.pa_predictor import (
    GaussianNLLPredictor,
    PAConSTPredictor,
    RidgePredictor,
    compute_gradient_conflict,
)
from pa_const.uncertainty.ood_eps_risk import OODEPSRiskScorer

spec = importlib.util.spec_from_file_location("u04", str(Path(__file__).resolve().parent / "04_bioinformatics_upgrade.py"))
u04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u04)

RAW_CRC = ROOT / "data" / "raw" / "visium_crc" / "extracted"
PROC_DIR = ROOT / "data" / "processed"
FEAT_DIR = ROOT / "data" / "features"
TAB_DIR = ROOT / "results" / "tables"

ENCODERS = ["resnet50", "dinov2_base", "phikon", "phikon_v2"]
PRIMARY_ENCODER = "phikon_v2"
ALPHAS = [0.05, 0.10, 0.20, 0.30]


def merge_table(path: Path, new_df: pd.DataFrame, cohort_col: str = "cohort", cohort_val: str = "visium_crc") -> None:
    if path.exists():
        old = pd.read_csv(path)
        old = old[old[cohort_col] != cohort_val]
        merged = pd.concat([old, new_df], ignore_index=True)
    else:
        merged = new_df
    merged.to_csv(path, index=False)
    print(f"[MERGED] {path.name}: total rows={len(merged)}")


def step1_prepare_crc() -> Path:
    proc_path = PROC_DIR / "visium_crc_cohort.npz"
    if proc_path.exists():
        print(f"[CACHE HIT] {proc_path}")
        return proc_path
    records = load_valdeolivas_crc_visium_cohort(RAW_CRC, min_spots=200)
    print(f"[CRC LOADED] {len(records)} slides, {len(set(r.patient_id for r in records))} patients, "
          f"{sum(len(r.pixel_coords) for r in records)} spots")
    assert len(records) >= 5, f"Expected >=5 CRC patient slides, got {len(records)}"

    genes, expr_by_slide, _ = prepare_cohort_matrices(records, n_top_genes=3000, min_slide_fraction=0.8)
    payload: dict[str, np.ndarray] = {
        "gene_names": np.array(genes, dtype=object),
        "slide_ids": np.array([r.slide_id for r in records], dtype=object),
        "patient_ids": np.array([r.patient_id for r in records], dtype=object),
        "image_paths": np.array([str(r.image_path) for r in records], dtype=object),
        "patch_sizes": np.array([r.patch_size for r in records], dtype=np.int32),
    }
    for r in records:
        sid = r.slide_id
        im = Image.open(r.image_path)
        w, h = im.size
        c = r.pixel_coords
        assert c[:, 0].min() >= 0 and c[:, 0].max() <= w + 5, f"{sid} X out of bounds vs {w}"
        assert c[:, 1].min() >= 0 and c[:, 1].max() <= h + 5, f"{sid} Y out of bounds vs {h}"
        print(f"  [VERIFIED BOUNDS] {sid} ({r.patient_id}): {len(c)} spots, img={im.size}, "
              f"coords=({c[:,0].min():.0f}..{c[:,0].max():.0f}, {c[:,1].min():.0f}..{c[:,1].max():.0f}), "
              f"annotated={r.labels is not None}")
        payload[f"expr__{sid}"] = expr_by_slide[sid]
        payload[f"pixel_coords__{sid}"] = r.pixel_coords.astype(np.float32)
        payload[f"array_coords__{sid}"] = r.array_coords.astype(np.float32)
        if r.labels is not None:
            payload[f"labels__{sid}"] = r.labels.astype(object)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(proc_path, **payload)
    print(f"[SAVED] {proc_path} ({len(genes)} HVGs)")
    return proc_path


def step2_extract_crc_features() -> None:
    import torch

    coh = np.load(PROC_DIR / "visium_crc_cohort.npz", allow_pickle=True)
    slide_ids = [str(s) for s in coh["slide_ids"]]
    image_paths = [Path(str(p)) for p in coh["image_paths"]]
    patch_sizes = [int(p) for p in coh["patch_sizes"]]
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for enc in ENCODERS:
        out_path = FEAT_DIR / f"visium_crc_{enc}.npz"
        if out_path.exists():
            print(f"[CACHE HIT] {out_path.name}")
            continue
        print(f"\n[EXTRACT] visium_crc x {enc} on {device} ...")
        bundle = load_encoder(enc, device=device)
        feats = {}
        for sid, ip, ps in zip(slide_ids, image_paths, patch_sizes):
            emb = extract_slide_embeddings(
                image_path=ip,
                pixel_coords=coh[f"pixel_coords__{sid}"],
                encoder_name=enc,
                patch_size=ps,
                batch_size=64,
                device=device,
                model_bundle=bundle,
            )
            uniq = len(np.unique(emb.round(3), axis=0))
            print(f"  {sid}: shape={emb.shape}, uniq={uniq}/{len(emb)}")
            assert uniq > len(emb) * 0.8, f"Embeddings collapsed on {sid}!"
            feats[sid] = emb
        del bundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        np.savez_compressed(out_path, **feats)
        print(f"[SAVED] {out_path.name}")


def step3_scaling_and_grad_conflict_crc() -> None:
    ref_d = u04.load_cached("visium_crc", PRIMARY_ENCODER, n_genes=1000)
    folds = make_patient_lopo_splits(ref_d["slide_to_patient"], n_cal_patients=1)
    sc_path = TAB_DIR / "exp1_scaling_visium_crc.csv"
    if sc_path.exists():
        print(f"[CACHE HIT] {sc_path.name}")
    else:
        print("\n=== CRC EXP 1: 4-Tier FM Scaling Ceiling ===")
        sc_rows = []
        for enc in ENCODERS:
            d = u04.load_cached("visium_crc", enc, n_genes=1000)
            sl = d["slides"]
            in_dim = sl[d["slide_ids"][0]]["X"].shape[1]
            for fold in folds:
                eps_ref = compute_train_fold_eps(
                    {s: ref_d["slides"][s]["X"] for s in fold.train_slides},
                    {s: sl[s]["Y"] for s in fold.train_slides},
                    list(fold.train_slides),
                    k=10,
                )
                eps_own = compute_train_fold_eps(
                    {s: sl[s]["X"] for s in fold.train_slides},
                    {s: sl[s]["Y"] for s in fold.train_slides},
                    list(fold.train_slides),
                    k=10,
                )
                eps_bins = stratify_genes_by_eps(eps_ref, n_quantiles=4)
                tr_list = [sl[s] for s in fold.train_slides]
                for arch in ["Ridge", "SpatialGAT"]:
                    mdl = (
                        RidgePredictor(alpha=100.0).fit(tr_list)
                        if arch == "Ridge"
                        else PAConSTPredictor(in_dim, 1000, use_spatial=True, gate_mode="uniform", epochs=60, seed=42 + fold.fold_id).fit(tr_list, eps_own)
                    )
                    y_t = np.concatenate([sl[s]["Y"] for s in fold.test_slides], axis=0)
                    y_p = np.concatenate([mdl.predict(sl[s]) for s in fold.test_slides], axis=0)
                    sc_rows.append({
                        "cohort": "visium_crc",
                        "encoder": enc,
                        "arch": arch,
                        "fold": fold.fold_id,
                        "mean_eps_own": float(eps_own.mean()),
                        **compute_prediction_metrics(y_t, y_p, eps_bins=eps_bins),
                    })
        pd.DataFrame(sc_rows).to_csv(sc_path, index=False)
        print("[SAVED] exp1_scaling_visium_crc.csv")

    print("\n=== CRC EXP 2: Shared-Encoder Gradient Conflict ===")
    sl = ref_d["slides"]
    in_dim = sl[ref_d["slide_ids"][0]]["X"].shape[1]
    gc_rows = []
    epochs_gc = 70
    ep_ticks = [ep for ep in range(epochs_gc) if ep % 5 == 0 or ep == epochs_gc - 1]
    for fold in folds:
        eps_tr = compute_train_fold_eps(
            {s: sl[s]["X"] for s in fold.train_slides},
            {s: sl[s]["Y"] for s in fold.train_slides},
            list(fold.train_slides),
            k=10,
        )
        tr_list = [sl[s] for s in fold.train_slides]
        mdl = PAConSTPredictor(in_dim, 1000, use_spatial=True, gate_mode="uniform", epochs=epochs_gc, seed=42 + fold.fold_id).fit(
            tr_list, eps_tr, track_conflict=True
        )
        for ep_i, val in zip(ep_ticks, mdl.grad_conflicts_):
            gc_rows.append({"cohort": "visium_crc", "fold": fold.fold_id, "epoch_idx": ep_i, "grad_cosine_high_vs_low": float(val)})
    pd.DataFrame(gc_rows).to_csv(TAB_DIR / "exp2_grad_conflict_visium_crc.csv", index=False)
    print("[SAVED] exp2_grad_conflict_visium_crc.csv")


def step4_uncertainty_downstream_and_cross_organ_visium() -> None:
    print("\n=== CRC STEP 4: Multi-Alpha + TISSUE + Downstream CRC Pathology ===")
    data = u04.load_cached("visium_crc", PRIMARY_ENCODER, n_genes=1000)
    coh_meta = np.load(PROC_DIR / "visium_crc_cohort.npz", allow_pickle=True)
    img_map = dict(zip([str(s) for s in coh_meta["slide_ids"]], [str(p) for p in coh_meta["image_paths"]]))
    slides = data["slides"]
    in_dim = slides[data["slide_ids"][0]]["X"].shape[1]
    folds = make_patient_lopo_splits(data["slide_to_patient"], n_cal_patients=1)

    cal_rows, unc_rows, bio_rows = [], [], []
    saved_case = False

    for fold in folds:
        eps_tr = compute_train_fold_eps(
            {s: slides[s]["X"] for s in fold.train_slides},
            {s: slides[s]["Y"] for s in fold.train_slides},
            list(fold.train_slides),
            k=10,
        )
        tr_list = [slides[s] for s in fold.train_slides]
        ca_list = [slides[s] for s in fold.cal_slides]
        te_list = [slides[s] for s in fold.test_slides]

        X_tr, y_tr = np.concatenate([s["X"] for s in tr_list]), np.concatenate([s["Y"] for s in tr_list])
        X_ca, y_ca = np.concatenate([s["X"] for s in ca_list]), np.concatenate([s["Y"] for s in ca_list])
        X_te, y_te = np.concatenate([s["X"] for s in te_list]), np.concatenate([s["Y"] for s in te_list])

        pa_mdl = PAConSTPredictor(in_dim, 1000, use_spatial=True, gate_mode="hybrid_stop", quantile_cutoff=0.4, epochs=70, seed=42 + fold.fold_id).fit(tr_list, eps_tr)
        nll_mdl = GaussianNLLPredictor(in_dim, 1000, use_spatial=True, epochs=70, seed=42 + fold.fold_id).fit(tr_list)

        tr_res = [pa_mdl.predict_with_aleatoric(s) for s in tr_list]
        ca_res = [pa_mdl.predict_with_aleatoric(s) for s in ca_list]
        te_res = [pa_mdl.predict_with_aleatoric(s) for s in te_list]
        mu_tr, ale_tr = np.concatenate([r[0] for r in tr_res]), np.concatenate([r[1] for r in tr_res])
        mu_ca, ale_ca = np.concatenate([r[0] for r in ca_res]), np.concatenate([r[1] for r in ca_res])
        mu_te, ale_te = np.concatenate([r[0] for r in te_res]), np.concatenate([r[1] for r in te_res])

        nll_ca_r = [nll_mdl.predict_with_std(s) for s in ca_list]
        nll_te_r = [nll_mdl.predict_with_std(s) for s in te_list]
        nll_mu_ca, nll_std_ca = np.concatenate([r[0] for r in nll_ca_r]), np.concatenate([r[1] for r in nll_ca_r])
        nll_mu_te, nll_std_te = np.concatenate([r[0] for r in nll_te_r]), np.concatenate([r[1] for r in nll_te_r])

        risk = OODEPSRiskScorer(k_ood=15, pca_dim=32, use_aleatoric=True).fit_reference(
            X_tr, np.abs(y_tr - mu_tr), eps_tr, train_ale_std=ale_tr
        )
        risk.fit_weights(X_ca, y_ca, mu_ca, ale_cal=ale_ca)
        s_ca, _ = risk.predict_scale(X_ca, ale_std=ale_ca)
        s_te, _ = risk.predict_scale(X_te, ale_std=ale_te)

        for alpha in ALPHAS:
            cp_n = SplitConformalBaseline(alpha=alpha).calibrate(y_ca, nll_mu_ca, nll_std_ca)
            lo_n, hi_n, _ = cp_n.predict_interval(nll_mu_te, nll_std_te)
            cp_u = SplitConformalBaseline(alpha=alpha).calibrate(y_ca, mu_ca, None)
            lo_u, hi_u, _ = cp_u.predict_interval(mu_te, None)
            tis = TISSUELocalConformal(alpha=alpha, k_graph=15, n_bins=4).calibrate(ca_list, [r[0] for r in ca_res])
            lo_t, hi_t, _, u_tis = tis.predict_interval(te_list, [r[0] for r in te_res])
            cp_l = LocalizedSpatialConformal(alpha=alpha, n_prototypes=24).calibrate(X_ca, y_ca, mu_ca, s_ca)
            lo_l, hi_l, w_l = cp_l.predict_interval(X_te, mu_te, s_te)

            for mname, lo, hi in [
                ("Gaussian_NLL", lo_n, hi_n),
                ("SplitCP_Uniform", lo_u, hi_u),
                ("TISSUE_Conformal", lo_t, hi_t),
                ("PA-ConST_LocalCP", lo_l, hi_l),
            ]:
                cm = compute_conformal_metrics(y_te, lo, hi, alpha=alpha)
                cal_rows.append({"cohort": "visium_crc", "fold": fold.fold_id, "alpha": alpha, "nominal_cov": 1.0 - alpha, "method": mname, **cm})

            if abs(alpha - 0.10) < 1e-6:
                for mname, m_mu, m_u, lo, hi in [
                    ("Gaussian_NLL", nll_mu_te, nll_std_te, lo_n, hi_n),
                    ("TISSUE_Conformal", mu_te, u_tis, lo_t, hi_t),
                    ("PA-ConST_RiskScale_s", mu_te, s_te, lo_l, hi_l),
                    ("PA-ConST_LocalCP_Width", mu_te, w_l, lo_l, hi_l),
                ]:
                    um = compute_uncertainty_metrics(y_te, m_mu, m_u)
                    cm = compute_conformal_metrics(y_te, lo, hi, alpha=0.10)
                    unc_rows.append({"cohort": "visium_crc", "fold": fold.fold_id, "method": mname, **um, **cm})

                # Downstream pathology validation on held-out CRC slide(s)
                offset = 0
                for sl in te_list:
                    ns = len(sl["Y"])
                    sl_y = y_te[offset : offset + ns]
                    sl_mu = mu_te[offset : offset + ns]
                    sl_w = w_l[offset : offset + ns]
                    offset += ns
                    if sl["labels"] is not None:
                        lbls = sl["labels"]
                        mean_rw = sl_w.mean(axis=0) / (np.std(y_tr, axis=0) + 1e-4)
                        z_e = (eps_tr - eps_tr.mean()) / (eps_tr.std() + 1e-6)
                        z_w = (mean_rw - mean_rw.mean()) / (mean_rw.std() + 1e-6)
                        jsc = z_e - 0.5 * z_w
                        tumor_bin = np.array([
                            1 if "tumor" in str(x).lower()
                            else (-1 if str(x).lower() in ("undetermined", "exclude", "nan", "") else 0)
                            for x in lbls
                        ])
                        # Save rich primary CRC slide with both tumor & normal mucosa as spatial case study
                        if (not saved_case) and (sl["slide_id"] == "SN048_A121573_Rep1" or ((tumor_bin == 1).sum() > 200 and (tumor_bin == 0).sum() > 200)):
                            np.savez_compressed(
                                TAB_DIR / "case_study_visium_crc.npz",
                                slide_id=np.array(sl["slide_id"], dtype=object),
                                image_path=np.array(img_map[sl["slide_id"]], dtype=object),
                                pixel_coords=sl["pixel_coords"],
                                labels=lbls,
                                pa_err=np.abs(sl_y - sl_mu),
                                pa_width=sl_w,
                            )
                            saved_case = True
                            print(f"  [SAVED CASE STUDY] case_study_visium_crc.npz ({sl['slide_id']})")

                        for sname, gm in [
                            ("True_ST_Oracle", None),
                            ("Predicted_All_1000", None),
                            ("Filtered_Top50_EPS", eps_tr >= np.quantile(eps_tr, 0.50)),
                            ("Filtered_Top50_PAConST_Joint", jsc >= np.quantile(jsc, 0.50)),
                            ("Filtered_Top25_EPS", eps_tr >= np.quantile(eps_tr, 0.75)),
                            ("Filtered_Top25_PAConST_Joint", jsc >= np.quantile(jsc, 0.75)),
                        ]:
                            mat = sl_y if sname == "True_ST_Oracle" else sl_mu
                            cl_m = evaluate_downstream_spatial_clustering(mat, lbls, gene_mask=gm)
                            if (tumor_bin == 1).sum() >= 15 and (tumor_bin == 0).sum() >= 15:
                                de_m = {"de_precision": 1.0, "de_fdr": 0.0, "de_f1": 1.0, "n_called": 1000} if sname == "True_ST_Oracle" else evaluate_downstream_de_fdr(sl_y, sl_mu, tumor_bin, gene_mask=gm)
                            else:
                                de_m = {"de_precision": np.nan, "de_fdr": np.nan, "de_f1": np.nan, "n_called": 0}
                            bio_rows.append({"cohort": "visium_crc", "slide_id": sl["slide_id"], "strategy": sname, **cl_m, **de_m})
        print(f"  [visium_crc] fold {fold.fold_id} calibration & downstream done")

    merge_table(TAB_DIR / "upgrade_multialpha_calibration.csv", pd.DataFrame(cal_rows))
    merge_table(TAB_DIR / "upgrade_uncertainty_with_tissue_and_scale.csv", pd.DataFrame(unc_rows))
    pd.DataFrame(bio_rows).to_csv(TAB_DIR / "exp5_downstream_biology_visium_crc.csv", index=False)
    print("[SAVED] exp5_downstream_biology_visium_crc.csv")

    # Same-Platform Cross-Organ Domain Shift: Wu2021 10x Visium Breast -> Valdeolivas2024 10x Visium CRC
    print("\n=== CRC STEP 4C: Same-Platform Cross-Organ Shift (Wu2021 Visium Breast -> Valdeolivas2024 Visium CRC) ===")
    src = u04.load_cached("visium_brca", PRIMARY_ENCODER, n_genes=2000)
    tgt = u04.load_cached("visium_crc", PRIMARY_ENCODER, n_genes=2000)
    shared = [g for g in src["gene_names"] if g in set(tgt["gene_names"])][:500]
    s_idx = [src["gene_names"].index(g) for g in shared]
    t_idx = [tgt["gene_names"].index(g) for g in shared]

    src_p = sorted(set(src["slide_to_patient"].values()))
    tr_p, ca_p = set(src_p[:-2]), set(src_p[-2:])
    tr_sids = tuple(s for s, p in src["slide_to_patient"].items() if p in tr_p)
    ca_sids = tuple(s for s, p in src["slide_to_patient"].items() if p in ca_p)
    te_sids = tuple(tgt["slide_ids"])

    src_sl = {s: {**src["slides"][s], "Y": src["slides"][s]["Y"][:, s_idx]} for s in src["slide_ids"]}
    tgt_sl = {s: {**tgt["slides"][s], "Y": tgt["slides"][s]["Y"][:, t_idx]} for s in tgt["slide_ids"]}

    eps_tr = compute_train_fold_eps({s: src_sl[s]["X"] for s in tr_sids}, {s: src_sl[s]["Y"] for s in tr_sids}, list(tr_sids), k=10)
    in_dim, ng = src_sl[tr_sids[0]]["X"].shape[1], len(shared)
    tr_list = [src_sl[s] for s in tr_sids]

    pa_m = PAConSTPredictor(in_dim, ng, use_spatial=True, gate_mode="hybrid_stop", epochs=70, seed=42).fit(tr_list, eps_tr)
    nll_m = GaussianNLLPredictor(in_dim, ng, use_spatial=True, epochs=70, seed=42).fit(tr_list)

    X_tr, y_tr = np.concatenate([src_sl[s]["X"] for s in tr_sids]), np.concatenate([src_sl[s]["Y"] for s in tr_sids])
    X_ca, y_ca = np.concatenate([src_sl[s]["X"] for s in ca_sids]), np.concatenate([src_sl[s]["Y"] for s in ca_sids])
    X_te, y_te = np.concatenate([tgt_sl[s]["X"] for s in te_sids]), np.concatenate([tgt_sl[s]["Y"] for s in te_sids])

    tr_r = [pa_m.predict_with_aleatoric(src_sl[s]) for s in tr_sids]
    ca_r = [pa_m.predict_with_aleatoric(src_sl[s]) for s in ca_sids]
    te_r = [pa_m.predict_with_aleatoric(tgt_sl[s]) for s in te_sids]
    mu_tr, ale_tr = np.concatenate([r[0] for r in tr_r]), np.concatenate([r[1] for r in tr_r])
    mu_ca, ale_ca = np.concatenate([r[0] for r in ca_r]), np.concatenate([r[1] for r in ca_r])
    mu_te, ale_te = np.concatenate([r[0] for r in te_r]), np.concatenate([r[1] for r in te_r])

    nc_r = [nll_m.predict_with_std(src_sl[s]) for s in ca_sids]
    nt_r = [nll_m.predict_with_std(tgt_sl[s]) for s in te_sids]
    nll_mu_ca, nll_std_ca = np.concatenate([r[0] for r in nc_r]), np.concatenate([r[1] for r in nc_r])
    nll_mu_te, nll_std_te = np.concatenate([r[0] for r in nt_r]), np.concatenate([r[1] for r in nt_r])

    risk = OODEPSRiskScorer(k_ood=15, pca_dim=32, use_aleatoric=True).fit_reference(X_tr, np.abs(y_tr - mu_tr), eps_tr, train_ale_std=ale_tr)
    risk.fit_weights(X_ca, y_ca, mu_ca, ale_cal=ale_ca)
    s_ca, c_ca = risk.predict_scale(X_ca, ale_std=ale_ca)
    s_te, c_te = risk.predict_scale(X_te, ale_std=ale_te)
    ood_ratio = float(c_te["d_ood_raw"].mean() / (c_ca["d_ood_raw"].mean() + 1e-6))

    cp_n = SplitConformalBaseline(alpha=0.10).calibrate(y_ca, nll_mu_ca, nll_std_ca)
    lo_n, hi_n, _ = cp_n.predict_interval(nll_mu_te, nll_std_te)
    cp_u = SplitConformalBaseline(alpha=0.10).calibrate(y_ca, mu_ca, None)
    lo_u, hi_u, w_u = cp_u.predict_interval(mu_te, None)
    tis = TISSUELocalConformal(alpha=0.10).calibrate([src_sl[s] for s in ca_sids], [r[0] for r in ca_r])
    lo_t, hi_t, _, u_t = tis.predict_interval([tgt_sl[s] for s in te_sids], [r[0] for r in te_r])
    cp_l = LocalizedSpatialConformal(alpha=0.10).calibrate(X_ca, y_ca, mu_ca, s_ca)
    lo_l, hi_l, w_l = cp_l.predict_interval(X_te, mu_te, s_te)

    xo_rows = []
    for name, m_mu, m_u, lo, hi in [
        ("Gaussian_NLL", nll_mu_te, nll_std_te, lo_n, hi_n),
        ("SplitCP_Uniform", mu_te, w_u, lo_u, hi_u),
        ("TISSUE_Conformal", mu_te, u_t, lo_t, hi_t),
        ("PA-ConST_RiskScale_s", mu_te, s_te, lo_l, hi_l),
        ("PA-ConST_Full_LocalCP", mu_te, w_l, lo_l, hi_l),
    ]:
        xo_rows.append({
            "transfer": "Wu2021_Visium_Breast_to_Valdeolivas2024_Visium_CRC",
            "method": name,
            "n_shared_genes": ng,
            "ood_shift_ratio": ood_ratio,
            **compute_uncertainty_metrics(y_te, m_mu, m_u),
            **compute_conformal_metrics(y_te, lo, hi, alpha=0.10),
        })
    pd.DataFrame(xo_rows).to_csv(TAB_DIR / "upgrade_cross_organ_visium_shift.csv", index=False)
    print(f"[SAVED] upgrade_cross_organ_visium_shift.csv (OOD shift ratio={ood_ratio:.2f}x)")


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    step1_prepare_crc()
    step2_extract_crc_features()
    step3_scaling_and_grad_conflict_crc()

    # Step 3 published baselines (3-seed + 1k/3k HVGs + Wilcoxon) merged cleanly
    old_3s = pd.read_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv")
    old_w = pd.read_csv(TAB_DIR / "upgrade_wilcoxon_tests.csv")
    u04.step3_published_baselines_and_multiseed(["visium_crc"])
    new_3s = pd.read_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv")
    new_w = pd.read_csv(TAB_DIR / "upgrade_wilcoxon_tests.csv")
    pd.concat([old_3s[old_3s["cohort"] != "visium_crc"], new_3s], ignore_index=True).to_csv(
        TAB_DIR / "upgrade_published_baselines_3seed.csv", index=False
    )
    pd.concat([old_w[old_w["cohort"] != "visium_crc"], new_w], ignore_index=True).to_csv(
        TAB_DIR / "upgrade_wilcoxon_tests.csv", index=False
    )

    step4_uncertainty_downstream_and_cross_organ_visium()

    # Step 5 Runtime & VRAM merged cleanly
    old_rt = pd.read_csv(TAB_DIR / "upgrade_runtime_vram.csv")
    u04.step5_runtime_and_vram_benchmark(["visium_crc"])
    new_rt = pd.read_csv(TAB_DIR / "upgrade_runtime_vram.csv")
    pd.concat([old_rt[old_rt["cohort"] != "visium_crc"], new_rt], ignore_index=True).to_csv(
        TAB_DIR / "upgrade_runtime_vram.csv", index=False
    )

    print(f"\n=== ALL VISIUM_CRC EXPERIMENTS COMPLETE in {(time.time() - t0)/60:.1f} min ===")


if __name__ == "__main__":
    main()
