"""Reconstruct slide-local expression, never rank genes across the full cohort."""

from pathlib import Path
import numpy as np
from pa_const.data import load_cscc_cohort, load_her2st_cohort
from pa_const.data.visium_loader import (
    load_wu2021_visium_cohort,
    load_valdeolivas_crc_visium_cohort,
)

D = Path("data/revision")
D.mkdir(parents=True, exist_ok=True)
for c, loader in [
    ("cscc", load_cscc_cohort),
    ("visium_crc", load_valdeolivas_crc_visium_cohort),
    ("her2st", load_her2st_cohort),
    ("visium_brca", load_wu2021_visium_cohort),
]:
    raw = Path("data/raw") / c
    records = loader(
        raw / "extracted" if c == "visium_crc" else raw,
        **({"min_spots": 200} if "visium" in c else {}),
    )
    # On a clean checkout only metadata and embeddings are needed from the old caches.
    processed = Path("data/processed")
    features = Path("data/features")
    for folder in (processed, features):
        folder.mkdir(parents=True, exist_ok=True)
    metadata = processed / f"{c}_cohort.npz"
    if not metadata.exists():
        payload = {
            k: np.array([getattr(r, k[:-1]) for r in records], str)
            for k in ("slide_ids", "patient_ids", "image_paths")
        }
        for r in records:
            for key in ("array_coords", "pixel_coords", "labels"):
                value = getattr(r, key)
                if value is not None:
                    payload[f"{key}__{r.slide_id}"] = value
        np.savez(metadata, **payload)
    for enc in ["phikon_v2", "phikon", "dinov2_base", "resnet50"]:
        fp = features / f"{c}_{enc}.npz"
        if fp.exists():
            continue
        from pa_const.encoders.extract import load_encoder, extract_slide_embeddings

        bundle = load_encoder(enc)
        arrays = {
            r.slide_id: extract_slide_embeddings(
                r.image_path,
                r.pixel_coords,
                enc,
                patch_size=r.patch_size,
                batch_size=32,
                model_bundle=bundle,
            )
            for r in records
        }
        np.savez(fp, **arrays)
        del arrays, bundle
    z = np.load(f"data/processed/{c}_cohort.npz", allow_pickle=True)
    assert list(z["slide_ids"]) == [r.slide_id for r in records]
    for i, r in enumerate(records):
        s = r.slide_id
        assert np.allclose(z["pixel_coords__" + s], r.pixel_coords)
        assert str(z["patient_ids"][i]) == r.patient_id
        df = r.counts_df
        assert df.columns.is_unique
        y = df.to_numpy(dtype="f", copy=True)
        y *= 1e4 / np.maximum(1, y.sum(1, keepdims=True))
        np.log1p(y, out=y)
        np.save(D / f"{c}_{s}.npy", np.asfortranarray(y))
        np.savez(
            D / f"{c}_{s}.npz",
            genes=np.array(df.columns, str),
            mean=y.mean(0),
            var=y.var(0),
        )
        print(
            c,
            s,
            r.patient_id,
            y.shape,
            r.patch_size,
            np.unique(np.asarray(r.labels, str)) if r.labels is not None else "",
        )
        del y
    del records
