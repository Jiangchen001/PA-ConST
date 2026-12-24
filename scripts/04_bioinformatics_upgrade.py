"""Bioinformatics Original Paper Upgrade Suite (Items 1-5):
  1. Download & process Wu et al. (Nat. Genet. 2021) 10x Visium Breast Cancer cohort (Zenodo 4739739)
  2. Extract 4-tier GPU FP16 pathology embeddings on 10x Visium (55 um high-density spots)
  3. 3-Seed Benchmark with Published Baselines (BLEEP, HisToGene-Style Spatial Transformer, TISSUE)
     + PA-ConST EPS plug-in gains + 3,000 HVG stress test + paired Wilcoxon signed-rank tests
  4. Multi-alpha Conformal Calibration Curves (alpha in {0.05, 0.10, 0.20, 0.30}) + Clean Scale vs Width
     reporting + Cross-Platform Shift (ST HER2ST -> 10x Visium Breast)
  5. Computational Runtime & Peak GPU VRAM Profiling Table (RTX 4070)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from pa_const.conformal import LocalizedSpatialConformal, SplitConformalBaseline
from pa_const.data.datasets import prepare_cohort_matrices
from pa_const.data.splits import make_patient_lopo_splits
from pa_const.data.visium_loader import load_wu2021_visium_cohort
from pa_const.encoders.extract import extract_slide_embeddings, load_encoder
from pa_const.eps import compute_train_fold_eps, stratify_genes_by_eps
from pa_const.evaluation import (
    compute_conformal_metrics,
    compute_prediction_metrics,
    compute_uncertainty_metrics,
    evaluate_downstream_de_fdr,
    evaluate_downstream_spatial_clustering,
)
from pa_const.models import GaussianNLLPredictor, PAConSTPredictor, RidgePredictor
from pa_const.models.baselines_published import (
    BLEEPPredictor,
    SpatialTransformerPredictor,
    TISSUELocalConformal,
)
from pa_const.uncertainty import OODEPSRiskScorer

ROOT = Path(__file__).resolve().parents[1]
RAW_VISIUM = ROOT / "data" / "raw" / "visium_brca"
PROC_DIR = ROOT / "data" / "processed"
FEAT_DIR = ROOT / "data" / "features"
TAB_DIR = ROOT / "results" / "tables"

PROXY = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
ENCODERS = ["resnet50", "dinov2_base", "phikon", "phikon_v2"]
PRIMARY_ENCODER = "phikon_v2"
SEEDS = [42, 123, 2026]
ALPHAS = [0.05, 0.10, 0.20, 0.30]


def step1_download_and_extract_visium() -> Path:
    """Download Wu et al. (Nat. Genet. 2021) 10x Visium Breast Cancer from Zenodo 4739739."""
    proc_path = PROC_DIR / "visium_brca_cohort.npz"
    if proc_path.exists():
        print(f"[CACHE HIT] {proc_path}")
        return proc_path

    RAW_VISIUM.mkdir(parents=True, exist_ok=True)
    import urllib.request

    handlers = [urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})] if PROXY else []
    opener = urllib.request.build_opener(*handlers)
    with opener.open("https://zenodo.org/api/records/4739739", timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    # Download only the 3 clean Visium archives (200.5 MB total; skip raw counts & images.pdf)
    needed_keys = {"spatial.tar.gz", "filtered_count_matrices.tar.gz", "metadata.tar.gz"}
    for item in meta.get("files", []):
        key = item["key"]
        size_mb = item["size"] / 1e6
        if key not in needed_keys:
            print(f"[SKIP] {key} ({size_mb:.1f} MB)")
            continue
        dst = RAW_VISIUM / key
        if not dst.exists() or dst.stat().st_size < max(1000, int(item["size"] * 0.98)):
            url = f"https://zenodo.org/api/records/4739739/files/{key}/content"
            print(f"[DOWNLOAD] {key} ({size_mb:.1f} MB) ...")
            subprocess.run(
                (["curl", "-x", PROXY, "-fSL", "--retry", "3", "-o", str(dst), url] if PROXY else ["curl", "-fSL", "--retry", "3", "-o", str(dst), url]),
                check=True,
            )
        # Extract zip/tar.gz archives automatically
        if key.endswith(".zip"):
            out_sub = RAW_VISIUM / key.replace(".zip", "")
            if not out_sub.exists() or len(list(out_sub.rglob("*.*"))) < 3:
                print(f"[UNZIP] {key} -> {out_sub}")
                with zipfile.ZipFile(dst, "r") as zf:
                    zf.extractall(out_sub)
        elif key.endswith((".tar.gz", ".tgz")):
            import tarfile

            out_sub = RAW_VISIUM / key.replace(".tar.gz", "").replace(".tgz", "")
            if not out_sub.exists() or len(list(out_sub.rglob("*.*"))) < 3:
                print(f"[UNTAR] {key} -> {out_sub}")
                with tarfile.open(dst, "r:gz") as tf:
                    tf.extractall(out_sub)

    records = load_wu2021_visium_cohort(RAW_VISIUM, min_spots=200)
    print(f"[VISIUM LOADED] {len(records)} slides, {sum(len(r.pixel_coords) for r in records)} spots")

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
        payload[f"expr__{sid}"] = expr_by_slide[sid]
        payload[f"pixel_coords__{sid}"] = r.pixel_coords.astype(np.float32)
        payload[f"array_coords__{sid}"] = r.array_coords.astype(np.float32)
        if r.labels is not None:
            payload[f"labels__{sid}"] = r.labels.astype(object)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(proc_path, **payload)
    print(f"[SAVED] {proc_path} (genes={len(genes)}, labeled={sum(r.labels is not None for r in records)})")
    return proc_path


def step2_extract_visium_features() -> None:
    """Extract 4-tier foundation model embeddings on Visium_BRCA using RTX 4070 FP16."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    coh = np.load(PROC_DIR / "visium_brca_cohort.npz", allow_pickle=True)
    slide_ids = [str(s) for s in coh["slide_ids"]]
    img_paths = [Path(str(p)) for p in coh["image_paths"]]
    patch_sizes = [int(ps) for ps in coh["patch_sizes"]] if "patch_sizes" in coh else [224] * len(slide_ids)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for enc in ENCODERS:
        out_path = FEAT_DIR / f"visium_brca_{enc}.npz"
        if out_path.exists():
            print(f"[CACHE HIT] {out_path}")
            continue
        t0 = time.time()
        print(f"[EXTRACT VISIUM] encoder={enc} on {device} ...")
        bundle = load_encoder(enc, device=device)
        feats = {}
        for sid, img_p, ps in zip(slide_ids, img_paths, patch_sizes):
            coords = coh[f"pixel_coords__{sid}"]
            emb = extract_slide_embeddings(
                image_path=img_p,
                pixel_coords=coords,
                encoder_name=enc,
                patch_size=ps,
                batch_size=64,
                device=device,
                model_bundle=bundle,
            )
            feats[sid] = emb
            print(f"  [Visium/{enc}] {sid}: {emb.shape} (patch={ps}px)")
        np.savez_compressed(out_path, **feats)
        print(f"[SAVED] {out_path} in {time.time() - t0:.1f}s")
        del bundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _ensure_3000_hvgs_processed(cohort: str) -> None:
    """Ensure processed cohort NPZ has 3,000 HVGs for 3,000-HVG stress test."""
    p = PROC_DIR / f"{cohort}_cohort.npz"
    coh = np.load(p, allow_pickle=True)
    if len(coh["gene_names"]) >= 3000:
        return
    print(f"[UPGRADE HVGs] Re-saving {cohort} with 3,000 HVGs (keeping identical slide order)...")
    from pa_const.data import load_cscc_cohort, load_her2st_cohort

    recs = load_her2st_cohort(ROOT / "data" / "raw" / "her2st") if cohort == "her2st" else load_cscc_cohort(ROOT / "data" / "raw" / "cscc")
    genes, expr, _ = prepare_cohort_matrices(recs, n_top_genes=3000, min_slide_fraction=0.75)
    payload = {
        "gene_names": np.array(genes, dtype=object),
        "slide_ids": np.array([r.slide_id for r in recs], dtype=object),
        "patient_ids": np.array([r.patient_id for r in recs], dtype=object),
        "image_paths": np.array([str(r.image_path) for r in recs], dtype=object),
    }
    for r in recs:
        payload[f"expr__{r.slide_id}"] = expr[r.slide_id]
        payload[f"pixel_coords__{r.slide_id}"] = r.pixel_coords.astype(np.float32)
        payload[f"array_coords__{r.slide_id}"] = r.array_coords.astype(np.float32)
        if r.labels is not None:
            payload[f"labels__{r.slide_id}"] = r.labels.astype(object)
    np.savez_compressed(p, **payload)
    print(f"[OK] {p} now stores {len(genes)} HVGs")


def load_cached(cohort: str, encoder: str, n_genes: int) -> dict:
    coh = np.load(PROC_DIR / f"{cohort}_cohort.npz", allow_pickle=True)
    feat = np.load(FEAT_DIR / f"{cohort}_{encoder}.npz", allow_pickle=True)
    n_avail = min(n_genes, len(coh["gene_names"]))
    gene_names = list(coh["gene_names"][:n_avail])
    slide_ids = [str(s) for s in coh["slide_ids"]]
    patient_ids = [str(p) for p in coh["patient_ids"]]
    s2p = dict(zip(slide_ids, patient_ids))
    slides = {}
    for sid in slide_ids:
        lbl_key = f"labels__{sid}"
        slides[sid] = {
            "slide_id": sid,
            "patient_id": s2p[sid],
            "X": feat[sid].astype(np.float32),
            "Y": coh[f"expr__{sid}"][:, :n_avail].astype(np.float32),
            "coords": coh[f"array_coords__{sid}"].astype(np.float32),
            "pixel_coords": coh[f"pixel_coords__{sid}"].astype(np.float32),
            "labels": coh[lbl_key] if lbl_key in coh else None,
        }
    return {"cohort": cohort, "gene_names": gene_names, "slide_ids": slide_ids, "slide_to_patient": s2p, "slides": slides}


def step3_published_baselines_and_multiseed(cohorts: list[str]) -> None:
    """Run 3-seed benchmark with BLEEP, SpatialTransformer, SpatialGAT, Ridge, MLP + PA-ConST plug-ins."""
    rows = []
    stat_rows = []
    for cohort in cohorts:
        print(f"\n=== UPGRADE STEP 3: Published Baselines + 3-Seed + 3000 HVG ({cohort.upper()}) ===")
        for n_genes in [1000, 3000]:
            data = load_cached(cohort, PRIMARY_ENCODER, n_genes=n_genes)
            slides = data["slides"]
            n_g = len(data["gene_names"])
            in_dim = slides[data["slide_ids"][0]]["X"].shape[1]
            folds = make_patient_lopo_splits(data["slide_to_patient"], n_cal_patients=1)

            # Collect per-gene PCC arrays for paired Wilcoxon tests (n_genes=3000 & 1000)
            per_gene_pccs: dict[str, list[np.ndarray]] = {}

            for fold in folds:
                eps_tr = compute_train_fold_eps(
                    {s: slides[s]["X"] for s in fold.train_slides},
                    {s: slides[s]["Y"] for s in fold.train_slides},
                    list(fold.train_slides),
                    k=10,
                )
                eps_bins = stratify_genes_by_eps(eps_tr, n_quantiles=4)
                train_list = [slides[s] for s in fold.train_slides]
                y_true = np.concatenate([slides[s]["Y"] for s in fold.test_slides], axis=0)

                # Deterministic Ridge baseline (run once per fold)
                ridge = RidgePredictor(alpha=100.0).fit(train_list)
                y_ridge = np.concatenate([ridge.predict(slides[s]) for s in fold.test_slides], axis=0)
                m_r = compute_prediction_metrics(y_true, y_ridge, eps_bins=eps_bins)
                rows.append({"cohort": cohort, "n_genes": n_g, "fold": fold.fold_id, "seed": 42, "method": "Ridge", **m_r})

                for seed in SEEDS:
                    specs = [
                        ("MLP_Uniform", lambda: PAConSTPredictor(in_dim, n_g, use_spatial=False, gate_mode="uniform", epochs=65, seed=seed).fit(train_list, eps_tr)),
                        ("MLP_PA_Plugin", lambda: PAConSTPredictor(in_dim, n_g, use_spatial=False, gate_mode="hybrid_stop", quantile_cutoff=0.5, epochs=65, seed=seed).fit(train_list, eps_tr)),
                        ("BLEEP", lambda: BLEEPPredictor(in_dim, n_g, use_eps_weight=False, epochs=55, seed=seed).fit(train_list, eps_tr)),
                        ("BLEEP_EPS_Plugin", lambda: BLEEPPredictor(in_dim, n_g, use_eps_weight=True, epochs=55, seed=seed).fit(train_list, eps_tr)),
                        ("HisToGene_Transformer", lambda: SpatialTransformerPredictor(in_dim, n_g, gate_mode="uniform", epochs=60, seed=seed).fit(train_list, eps_tr)),
                        ("HisToGene_PA_Plugin", lambda: SpatialTransformerPredictor(in_dim, n_g, gate_mode="hybrid_stop", quantile_cutoff=0.5, epochs=60, seed=seed).fit(train_list, eps_tr)),
                        ("SpatialGAT_Uniform", lambda: PAConSTPredictor(in_dim, n_g, use_spatial=True, gate_mode="uniform", epochs=65, seed=seed).fit(train_list, eps_tr)),
                        ("PA-ConST_HybridStop", lambda: PAConSTPredictor(in_dim, n_g, use_spatial=True, gate_mode="hybrid_stop", quantile_cutoff=0.5, epochs=65, seed=seed).fit(train_list, eps_tr)),
                    ]
                    for mname, builder in specs:
                        mdl = builder()
                        y_pred = np.concatenate([mdl.predict(slides[s]) for s in fold.test_slides], axis=0)
                        m = compute_prediction_metrics(y_true, y_pred, eps_bins=eps_bins)
                        rows.append({"cohort": cohort, "n_genes": n_g, "fold": fold.fold_id, "seed": seed, "method": mname, **m})

                        if seed == SEEDS[0]:
                            # Store Q4 per-gene PCC for paired Wilcoxon test
                            q4 = np.where(eps_bins == 3)[0]
                            g_pcc = np.array([
                                np.corrcoef(y_true[:, g], y_pred[:, g])[0, 1] if (np.std(y_true[:, g]) > 1e-12 and np.std(y_pred[:, g]) > 1e-12) else np.nan
                                for g in q4
                            ])
                            per_gene_pccs.setdefault(mname, []).append(g_pcc)

                print(f"  [{cohort}/{n_g} HVGs] fold {fold.fold_id} done (3 seeds × 8 models)")

            # Compute paired Wilcoxon signed-rank tests on Q4 gene PCCs across all folds
            pairs = [
                ("PA-ConST_HybridStop", "SpatialGAT_Uniform"),
                ("PA-ConST_HybridStop", "BLEEP"),
                ("PA-ConST_HybridStop", "HisToGene_Transformer"),
                ("MLP_PA_Plugin", "MLP_Uniform"),
                ("BLEEP_EPS_Plugin", "BLEEP"),
                ("HisToGene_PA_Plugin", "HisToGene_Transformer"),
            ]
            for a_name, b_name in pairs:
                a_vec = np.concatenate(per_gene_pccs[a_name])
                b_vec = np.concatenate(per_gene_pccs[b_name])
                ok = np.isfinite(a_vec) & np.isfinite(b_vec)
                diff = a_vec[ok] - b_vec[ok]
                if len(diff) > 10 and np.any(diff != 0):
                    stat, pval = wilcoxon(a_vec[ok], b_vec[ok], alternative="greater")
                else:
                    stat, pval = np.nan, np.nan
                stat_rows.append(
                    {
                        "cohort": cohort,
                        "n_genes": n_g,
                        "method_a": a_name,
                        "method_b": b_name,
                        "mean_diff_q4_pcc": float(np.mean(diff)),
                        "wilcoxon_stat": float(stat),
                        "wilcoxon_pval_one_sided": float(pval),
                        "n_gene_fold_pairs": int(ok.sum()),
                    }
                )

        pd.DataFrame(rows).to_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv", index=False)
        pd.DataFrame(stat_rows).to_csv(TAB_DIR / "upgrade_wilcoxon_tests.csv", index=False)
    print("[SAVED] upgrade_published_baselines_3seed.csv & upgrade_wilcoxon_tests.csv")


def step4_multialpha_tissue_visium_and_crossplatform(cohorts: list[str]) -> None:
    """Run Exp 1 on Visium, Multi-alpha Conformal + TISSUE + Scale-vs-Width across all 3 cohorts,
    Visium downstream pathologist validation, and ST -> 10x Visium cross-platform transfer."""
    # 4A) Scaling ceiling on Visium_BRCA
    if "visium_brca" in cohorts:
        print("\n=== UPGRADE 4A: Visium_BRCA Scaling Ceiling ===")
        ref_d = load_cached("visium_brca", PRIMARY_ENCODER, n_genes=1000)
        folds_v = make_patient_lopo_splits(ref_d["slide_to_patient"], n_cal_patients=1)
        sc_rows = []
        for enc in ENCODERS:
            d = load_cached("visium_brca", enc, n_genes=1000)
            sl = d["slides"]
            in_dim = sl[d["slide_ids"][0]]["X"].shape[1]
            for fold in folds_v:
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
                    sc_rows.append({"cohort": "visium_brca", "encoder": enc, "arch": arch, "fold": fold.fold_id, "mean_eps_own": float(eps_own.mean()), **compute_prediction_metrics(y_t, y_p, eps_bins=eps_bins)})
        pd.DataFrame(sc_rows).to_csv(TAB_DIR / "exp1_scaling_visium_brca.csv", index=False)
        print("[SAVED] exp1_scaling_visium_brca.csv")

    # 4B) Multi-alpha calibration + TISSUE + clean Scale vs Width + Visium downstream biology
    cal_rows = []
    unc_rows = []
    vis_bio_rows = []

    for cohort in cohorts:
        print(f"\n=== UPGRADE 4B: Multi-Alpha Calibration + TISSUE ({cohort.upper()}) ===")
        data = load_cached(cohort, PRIMARY_ENCODER, n_genes=1000)
        slides = data["slides"]
        in_dim = slides[data["slide_ids"][0]]["X"].shape[1]
        folds = make_patient_lopo_splits(data["slide_to_patient"], n_cal_patients=1)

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

            X_tr = np.concatenate([s["X"] for s in tr_list], axis=0)
            y_tr = np.concatenate([s["Y"] for s in tr_list], axis=0)
            X_ca = np.concatenate([s["X"] for s in ca_list], axis=0)
            y_ca = np.concatenate([s["Y"] for s in ca_list], axis=0)
            X_te = np.concatenate([s["X"] for s in te_list], axis=0)
            y_te = np.concatenate([s["Y"] for s in te_list], axis=0)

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

            # Evaluate multi-alpha calibration curves across 4 nominal levels
            for alpha in ALPHAS:
                # 1. Gaussian NLL + SplitCP
                cp_n = SplitConformalBaseline(alpha=alpha).calibrate(y_ca, nll_mu_ca, nll_std_ca)
                lo_n, hi_n, _ = cp_n.predict_interval(nll_mu_te, nll_std_te)
                # 2. Standard Uniform SplitCP
                cp_u = SplitConformalBaseline(alpha=alpha).calibrate(y_ca, mu_ca, None)
                lo_u, hi_u, _ = cp_u.predict_interval(mu_te, None)
                # 3. TISSUE (Nature Methods 2024) cell/spot-graph stratified conformal
                tis = TISSUELocalConformal(alpha=alpha, k_graph=15, n_bins=4).calibrate(ca_list, [r[0] for r in ca_res])
                lo_t, hi_t, w_t, u_tis = tis.predict_interval(te_list, [r[0] for r in te_res])
                # 4. PA-ConST Full LocalCP
                cp_l = LocalizedSpatialConformal(alpha=alpha, n_prototypes=24).calibrate(X_ca, y_ca, mu_ca, s_ca)
                lo_l, hi_l, w_l = cp_l.predict_interval(X_te, mu_te, s_te)

                for mname, lo, hi in [
                    ("Gaussian_NLL", lo_n, hi_n),
                    ("SplitCP_Uniform", lo_u, hi_u),
                    ("TISSUE_Conformal", lo_t, hi_t),
                    ("PA-ConST_LocalCP", lo_l, hi_l),
                ]:
                    cm = compute_conformal_metrics(y_te, lo, hi, alpha=alpha)
                    cal_rows.append({"cohort": cohort, "fold": fold.fold_id, "alpha": alpha, "nominal_cov": 1.0 - alpha, "method": mname, **cm})

                # At main alpha=0.10, record clean Scale-vs-Width + TISSUE comparison
                if abs(alpha - 0.10) < 1e-6:
                    for mname, m_mu, m_u, lo, hi in [
                        ("Gaussian_NLL", nll_mu_te, nll_std_te, lo_n, hi_n),
                        ("TISSUE_Conformal", mu_te, u_tis, lo_t, hi_t),
                        ("PA-ConST_RiskScale_s", mu_te, s_te, lo_l, hi_l),
                        ("PA-ConST_LocalCP_Width", mu_te, w_l, lo_l, hi_l),
                    ]:
                        um = compute_uncertainty_metrics(y_te, m_mu, m_u)
                        cm = compute_conformal_metrics(y_te, lo, hi, alpha=0.10)
                        unc_rows.append({"cohort": cohort, "fold": fold.fold_id, "method": mname, **um, **cm})

                    # Downstream pathology validation on Visium_BRCA if pathologist labels exist
                    if cohort == "visium_brca":
                        offset = 0
                        for sl in te_list:
                            ns = len(sl["Y"])
                            sl_y, sl_mu, sl_w = y_te[offset : offset + ns], mu_te[offset : offset + ns], w_l[offset : offset + ns]
                            offset += ns
                            if sl["labels"] is not None:
                                lbls = sl["labels"]
                                mean_rw = sl_w.mean(axis=0) / (np.std(y_tr, axis=0) + 1e-4)
                                z_e = (eps_tr - eps_tr.mean()) / (eps_tr.std() + 1e-6)
                                z_w = (mean_rw - mean_rw.mean()) / (mean_rw.std() + 1e-6)
                                jsc = z_e - 0.5 * z_w
                                tumor_bin = np.array([
                                    1 if any(k in str(x).lower() for k in ("cancer", "invasive", "dcis", "tumor"))
                                    else (0 if str(x).lower() not in ("undetermined", "nan", "", "artefact") else -1)
                                    for x in lbls
                                ])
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
                                    de_m = {"de_precision": 1.0, "de_fdr": 0.0, "de_f1": 1.0, "n_called": 1000} if sname == "True_ST_Oracle" else evaluate_downstream_de_fdr(sl_y, sl_mu, tumor_bin, gene_mask=gm)
                                    vis_bio_rows.append({"cohort": "visium_brca", "slide_id": sl["slide_id"], "strategy": sname, **cl_m, **de_m})

    pd.DataFrame(cal_rows).to_csv(TAB_DIR / "upgrade_multialpha_calibration.csv", index=False)
    pd.DataFrame(unc_rows).to_csv(TAB_DIR / "upgrade_uncertainty_with_tissue_and_scale.csv", index=False)
    if vis_bio_rows:
        pd.DataFrame(vis_bio_rows).to_csv(TAB_DIR / "exp5_downstream_biology_visium_brca.csv", index=False)

    # 4C) Cross-Platform Domain Shift: Legacy ST (HER2ST Breast) -> Modern 10x Visium (Wu2021 Breast)
    if "visium_brca" in cohorts:
        print("\n=== UPGRADE 4C: Cross-Platform Shift (HER2ST ST -> Wu2021 10x Visium Breast) ===")
        src = load_cached("her2st", PRIMARY_ENCODER, n_genes=2000)
        tgt = load_cached("visium_brca", PRIMARY_ENCODER, n_genes=2000)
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

        xp_rows = []
        for name, m_mu, m_u, lo, hi in [
            ("Gaussian_NLL", nll_mu_te, nll_std_te, lo_n, hi_n),
            ("SplitCP_Uniform", mu_te, w_u, lo_u, hi_u),
            ("TISSUE_Conformal", mu_te, u_t, lo_t, hi_t),
            ("PA-ConST_RiskScale_s", mu_te, s_te, lo_l, hi_l),
            ("PA-ConST_Full_LocalCP", mu_te, w_l, lo_l, hi_l),
        ]:
            xp_rows.append(
                {
                    "transfer": "HER2ST_ST_to_Wu2021_Visium",
                    "method": name,
                    "n_shared_genes": ng,
                    "ood_shift_ratio": ood_ratio,
                    **compute_uncertainty_metrics(y_te, m_mu, m_u),
                    **compute_conformal_metrics(y_te, lo, hi, alpha=0.10),
                }
            )
        pd.DataFrame(xp_rows).to_csv(TAB_DIR / "upgrade_cross_platform_shift.csv", index=False)
        print(f"[SAVED] upgrade_cross_platform_shift.csv (OOD shift ratio={ood_ratio:.2f}x)")


def step5_runtime_and_vram_benchmark(cohorts: list[str]) -> None:
    """Measure wall-clock runtime (s) and peak GPU VRAM (MB) on RTX 4070 across ST & Visium."""
    print("\n=== UPGRADE STEP 5: Runtime & Peak GPU VRAM Profiling ===")
    rows = []
    for cohort in cohorts:
        data = load_cached(cohort, PRIMARY_ENCODER, n_genes=1000)
        slides = data["slides"]
        folds = make_patient_lopo_splits(data["slide_to_patient"], n_cal_patients=1)
        f0 = folds[0]
        tr_list = [slides[s] for s in f0.train_slides]
        ca_list = [slides[s] for s in f0.cal_slides]
        te_list = [slides[s] for s in f0.test_slides]
        n_tr_spots = sum(len(s["X"]) for s in tr_list)
        n_te_spots = sum(len(s["X"]) for s in te_list)
        in_dim = tr_list[0]["X"].shape[1]

        # 1) Closed-form EPS time
        t0 = time.perf_counter()
        eps_tr = compute_train_fold_eps({s: slides[s]["X"] for s in f0.train_slides}, {s: slides[s]["Y"] for s in f0.train_slides}, list(f0.train_slides), k=10)
        t_eps = time.perf_counter() - t0
        rows.append({"cohort": cohort, "stage": "Train-Fold GMRF-EPS (1000 genes)", "n_spots": n_tr_spots, "wall_sec": round(t_eps, 3), "peak_vram_mb": 0.0})

        # 2) PA-ConST Module A training + GPU VRAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pa_m = PAConSTPredictor(in_dim, 1000, use_spatial=True, gate_mode="hybrid_stop", epochs=70, seed=42).fit(tr_list, eps_tr)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            vram_pa = torch.cuda.max_memory_allocated() / 1e6
        else:
            vram_pa = 0.0
        t_pa = time.perf_counter() - t0
        rows.append({"cohort": cohort, "stage": "Module A Training (70 epochs)", "n_spots": n_tr_spots, "wall_sec": round(t_pa, 3), "peak_vram_mb": round(vram_pa, 1)})

        # 3) Module B + C OOD-EPS + Localized Spatial Conformal Calibration + Inference
        X_tr, y_tr = np.concatenate([s["X"] for s in tr_list]), np.concatenate([s["Y"] for s in tr_list])
        X_ca, y_ca = np.concatenate([s["X"] for s in ca_list]), np.concatenate([s["Y"] for s in ca_list])
        X_te = np.concatenate([s["X"] for s in te_list])
        mu_tr, ale_tr = zip(*[pa_m.predict_with_aleatoric(s) for s in tr_list])
        mu_ca, ale_ca = zip(*[pa_m.predict_with_aleatoric(s) for s in ca_list])
        mu_te, ale_te = zip(*[pa_m.predict_with_aleatoric(s) for s in te_list])
        mu_tr, ale_tr = np.concatenate(mu_tr), np.concatenate(ale_tr)
        mu_ca, ale_ca = np.concatenate(mu_ca), np.concatenate(ale_ca)
        mu_te, ale_te = np.concatenate(mu_te), np.concatenate(ale_te)

        t0 = time.perf_counter()
        risk = OODEPSRiskScorer(k_ood=15, pca_dim=32, use_aleatoric=True).fit_reference(X_tr, np.abs(y_tr - mu_tr), eps_tr, train_ale_std=ale_tr)
        risk.fit_weights(X_ca, y_ca, mu_ca, ale_cal=ale_ca)
        s_ca, _ = risk.predict_scale(X_ca, ale_std=ale_ca)
        s_te, _ = risk.predict_scale(X_te, ale_std=ale_te)
        cp = LocalizedSpatialConformal(alpha=0.10, n_prototypes=24).calibrate(X_ca, y_ca, mu_ca, s_ca)
        _ = cp.predict_interval(X_te, mu_te, s_te)
        t_bc = time.perf_counter() - t0
        rows.append({"cohort": cohort, "stage": "Module B+C OOD-EPS + LocalCP", "n_spots": n_te_spots, "wall_sec": round(t_bc, 3), "peak_vram_mb": 0.0})

        # 4) Compare against 5x Deep Ensemble training cost
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for k in range(5):
            PAConSTPredictor(in_dim, 1000, use_spatial=True, gate_mode="uniform", epochs=60, seed=100 + k).fit(tr_list, eps_tr)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            vram_ens = torch.cuda.max_memory_allocated() / 1e6
        else:
            vram_ens = 0.0
        t_ens = time.perf_counter() - t0
        rows.append({"cohort": cohort, "stage": "Baseline: Deep Ensemble (5x)", "n_spots": n_tr_spots, "wall_sec": round(t_ens, 3), "peak_vram_mb": round(vram_ens, 1)})

    pd.DataFrame(rows).to_csv(TAB_DIR / "upgrade_runtime_vram.csv", index=False)
    print("[SAVED] upgrade_runtime_vram.csv")


def main() -> None:
    t0 = time.time()
    step1_download_and_extract_visium()
    step2_extract_visium_features()
    _ensure_3000_hvgs_processed("her2st")
    _ensure_3000_hvgs_processed("cscc")

    cohorts = ["her2st", "cscc", "visium_brca"]
    step3_published_baselines_and_multiseed(cohorts)
    step4_multialpha_tissue_visium_and_crossplatform(cohorts)
    step5_runtime_and_vram_benchmark(cohorts)
    print(f"\n[BIOINFORMATICS UPGRADE SUITE COMPLETE] Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
