"""Step 1: Preprocess HER2ST & cSCC cohorts and cache GPU FP16 pathology embeddings."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from pa_const.data import load_cscc_cohort, load_her2st_cohort, prepare_cohort_matrices
from pa_const.encoders.extract import extract_slide_embeddings, load_encoder

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FEAT_DIR = ROOT / "data" / "features"


def save_cohort_processed(
    cohort_name: str,
    records: list,
    n_top_genes: int = 2000,
) -> Path:
    """Save standardized expression matrices, coordinates, patient IDs, and labels."""
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    genes, expr_by_slide, slide_to_patient = prepare_cohort_matrices(
        records, n_top_genes=n_top_genes, min_slide_fraction=0.75
    )

    payload: dict[str, np.ndarray] = {
        "gene_names": np.array(genes, dtype=object),
        "slide_ids": np.array([r.slide_id for r in records], dtype=object),
        "patient_ids": np.array([r.patient_id for r in records], dtype=object),
        "image_paths": np.array([str(r.image_path) for r in records], dtype=object),
    }
    for r in records:
        sid = r.slide_id
        payload[f"expr__{sid}"] = expr_by_slide[sid]
        payload[f"pixel_coords__{sid}"] = r.pixel_coords.astype(np.float32)
        payload[f"array_coords__{sid}"] = r.array_coords.astype(np.float32)
        if r.labels is not None:
            payload[f"labels__{sid}"] = r.labels.astype(object)

    out_path = PROC_DIR / f"{cohort_name.lower()}_cohort.npz"
    np.savez_compressed(out_path, **payload)
    total_spots = sum(len(r.pixel_coords) for r in records)
    n_patients = len(set(slide_to_patient.values()))
    n_labeled = sum(1 for r in records if r.labels is not None)
    print(
        f"[COHORT] {cohort_name}: {len(records)} slides, {n_patients} patients, "
        f"{total_spots} spots, {len(genes)} HVGs, {n_labeled} pathologist-labeled slides -> {out_path}"
    )
    return out_path


def extract_for_cohort(
    cohort_name: str,
    records: list,
    encoders: list[str],
    batch_size: int = 64,
    patch_size: int = 224,
) -> None:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DEVICE] Extracting features on {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    for enc in encoders:
        out_path = FEAT_DIR / f"{cohort_name.lower()}_{enc}.npz"
        if out_path.exists():
            print(f"[CACHE HIT] {out_path}")
            continue

        t0 = time.time()
        print(f"[LOAD ENCODER] {enc} ...")
        bundle = load_encoder(enc, device=device)
        feats: dict[str, np.ndarray] = {}
        for idx, r in enumerate(records, 1):
            emb = extract_slide_embeddings(
                image_path=r.image_path,
                pixel_coords=r.pixel_coords,
                encoder_name=enc,
                patch_size=patch_size,
                batch_size=batch_size,
                device=device,
                model_bundle=bundle,
            )
            feats[r.slide_id] = emb
            if idx % 6 == 0 or idx == len(records):
                print(f"  [{cohort_name}/{enc}] {idx}/{len(records)} slides ({r.slide_id}: {emb.shape})")

        np.savez_compressed(out_path, **feats)
        dt = time.time() - t0
        print(f"[SAVED] {out_path} in {dt:.1f}s")

        # Release GPU memory between foundation models
        del bundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=["her2st", "cscc"])
    parser.add_argument(
        "--encoders",
        nargs="+",
        default=["resnet50", "dinov2_base", "phikon", "phikon_v2"],
    )
    parser.add_argument("--n-genes", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    # Use local proxy if present so Hugging Face models download smoothly
    
    summary = {}
    for cohort in args.cohorts:
        c = cohort.lower()
        proc_path = PROC_DIR / f"{c}_cohort.npz"
        if proc_path.exists():
            print(f"[PREPROCESSED HIT] Loading slide metadata from {proc_path}")
            coh = np.load(proc_path, allow_pickle=True)
            from types import SimpleNamespace
            records = []
            for sid, pid, img_p in zip(coh["slide_ids"], coh["patient_ids"], coh["image_paths"]):
                records.append(
                    SimpleNamespace(
                        slide_id=str(sid),
                        patient_id=str(pid),
                        image_path=Path(str(img_p)),
                        pixel_coords=coh[f"pixel_coords__{sid}"],
                    )
                )
        else:
            if c == "her2st":
                records = load_her2st_cohort(RAW_DIR / "her2st")
            elif c == "cscc":
                records = load_cscc_cohort(RAW_DIR / "cscc")
            else:
                raise ValueError(f"Unknown cohort: {cohort}")
            save_cohort_processed(cohort.upper(), records, n_top_genes=args.n_genes)

        extract_for_cohort(cohort.upper(), records, args.encoders, batch_size=args.batch_size)
        summary[c] = {
            "n_slides": len(records),
            "n_patients": len(set(r.patient_id for r in records)),
            "n_spots": int(sum(len(r.pixel_coords) for r in records)),
            "encoders": args.encoders,
        }

    with open(PROC_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[DONE] All cohorts preprocessed and embeddings cached.")


if __name__ == "__main__":
    main()
