"""Re-run ONLY Visium_BRCA after fixing tissue_hires_image.png coordinate scaling,
merging cleanly into existing HER2ST & cSCC upgrade CSV tables."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

spec = importlib.util.spec_from_file_location("u04", str(Path(__file__).resolve().parent / "04_bioinformatics_upgrade.py"))
u04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u04)

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FEAT_DIR = ROOT / "data" / "features"
TAB_DIR = ROOT / "results" / "tables"


def merge_table(path: Path, new_df: pd.DataFrame, cohort_col: str = "cohort", cohort_val: str = "visium_brca") -> None:
    if path.exists():
        old = pd.read_csv(path)
        old = old[old[cohort_col] != cohort_val]
        merged = pd.concat([old, new_df], ignore_index=True)
    else:
        merged = new_df
    merged.to_csv(path, index=False)
    print(f"[MERGED] {path.name}: total rows={len(merged)}")


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    # 1. Remove stale Visium processed NPZ and stale feature caches
    for p in [PROC_DIR / "visium_brca_cohort.npz"] + list(FEAT_DIR.glob("visium_brca_*.npz")):
        if p.exists():
            p.unlink()
            print(f"[REMOVED STALE] {p.name}")

    # 2. Reload Visium cleanly with tissue_hires_image.png + tissue_hires_scalef
    u04.step1_download_and_extract_visium()

    # Verify coordinates are strictly inside image bounds BEFORE extracting features!
    coh = np.load(PROC_DIR / "visium_brca_cohort.npz", allow_pickle=True)
    for sid, img_p in zip(coh["slide_ids"], coh["image_paths"]):
        im = Image.open(str(img_p))
        c = coh[f"pixel_coords__{sid}"]
        w, h = im.size
        assert c[:, 0].min() >= 0 and c[:, 0].max() <= w + 5, f"{sid} X out of bounds: {c[:,0].min()}..{c[:,0].max()} vs {w}"
        assert c[:, 1].min() >= 0 and c[:, 1].max() <= h + 5, f"{sid} Y out of bounds: {c[:,1].min()}..{c[:,1].max()} vs {h}"
        print(f"  [VERIFIED BOUNDS] {sid}: {Path(str(img_p)).name} {im.size}, coords=({c[:,0].min():.0f}..{c[:,0].max():.0f}, {c[:,1].min():.0f}..{c[:,1].max():.0f})")

    # 3. Extract 4-tier embeddings on RTX 4070
    u04.step2_extract_visium_features()
    feat = np.load(FEAT_DIR / "visium_brca_phikon_v2.npz", allow_pickle=True)
    for sid in coh["slide_ids"]:
        e = feat[str(sid)]
        uniq = len(np.unique(e.round(3), axis=0))
        print(f"  [VERIFIED EMB] {sid}: shape={e.shape}, uniq={uniq}/{len(e)}")
        assert uniq > len(e) * 0.8, f"Embeddings collapsed on {sid}!"

    # 4. Run Step 3 (Visium only) and merge with existing HER2ST & cSCC tables
    old_3s = pd.read_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv")
    old_w = pd.read_csv(TAB_DIR / "upgrade_wilcoxon_tests.csv")
    old_cal = pd.read_csv(TAB_DIR / "upgrade_multialpha_calibration.csv")
    old_unc = pd.read_csv(TAB_DIR / "upgrade_uncertainty_with_tissue_and_scale.csv")
    old_rt = pd.read_csv(TAB_DIR / "upgrade_runtime_vram.csv")

    u04.step3_published_baselines_and_multiseed(["visium_brca"])
    new_3s = pd.read_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv")
    new_w = pd.read_csv(TAB_DIR / "upgrade_wilcoxon_tests.csv")
    pd.concat([old_3s[old_3s["cohort"] != "visium_brca"], new_3s], ignore_index=True).to_csv(TAB_DIR / "upgrade_published_baselines_3seed.csv", index=False)
    pd.concat([old_w[old_w["cohort"] != "visium_brca"], new_w], ignore_index=True).to_csv(TAB_DIR / "upgrade_wilcoxon_tests.csv", index=False)

    # 5. Run Step 4 (Visium scaling + multi-alpha + TISSUE + downstream + ST->Visium transfer)
    u04.step4_multialpha_tissue_visium_and_crossplatform(["visium_brca"])
    new_cal = pd.read_csv(TAB_DIR / "upgrade_multialpha_calibration.csv")
    new_unc = pd.read_csv(TAB_DIR / "upgrade_uncertainty_with_tissue_and_scale.csv")
    pd.concat([old_cal[old_cal["cohort"] != "visium_brca"], new_cal], ignore_index=True).to_csv(TAB_DIR / "upgrade_multialpha_calibration.csv", index=False)
    pd.concat([old_unc[old_unc["cohort"] != "visium_brca"], new_unc], ignore_index=True).to_csv(TAB_DIR / "upgrade_uncertainty_with_tissue_and_scale.csv", index=False)

    # 6. Run Step 5 (Runtime & VRAM on Visium) and merge
    u04.step5_runtime_and_vram_benchmark(["visium_brca"])
    new_rt = pd.read_csv(TAB_DIR / "upgrade_runtime_vram.csv")
    pd.concat([old_rt[old_rt["cohort"] != "visium_brca"], new_rt], ignore_index=True).to_csv(TAB_DIR / "upgrade_runtime_vram.csv", index=False)

    print(f"\n[VISIUM FIX & MERGE COMPLETE] Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
