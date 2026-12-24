"""Loader for Wu et al. (Nature Genetics 2021) Breast Cancer 10x Visium cohort (Zenodo 4739739).

6 human breast cancer patients (4 TNBC: CID44971, 1142243F, 1160920F, CID4465;
2 ER+: CID4290, CID4535) profiled on modern high-density 10x Genomics Visium (55 um spots,
~1,000-4,800 spots per section) with pathologist annotations and full H&E tissue images.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

from pa_const.data.datasets import SlideRecord


def _is_gzip(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def _read_10x_mtx(mtx_dir: Path) -> pd.DataFrame:
    """Read standard 10x SpaceRanger matrix.mtx(.gz) + barcodes + features into (spots, genes) DF.

    Inspects magic bytes rather than filename suffix (handles plain-text files named ``*.gz``).
    """
    mtx_file = next(iter(sorted(mtx_dir.glob("matrix.mtx*"))), None)
    bc_file = next(iter(sorted(mtx_dir.glob("barcodes.tsv*"))), None)
    feat_file = next(iter(sorted(mtx_dir.glob("features.tsv*")) + sorted(mtx_dir.glob("genes.tsv*"))), None)
    if mtx_file is None or bc_file is None or feat_file is None:
        raise FileNotFoundError(f"Incomplete 10x mtx folder: {mtx_dir}")

    if _is_gzip(mtx_file):
        with gzip.open(mtx_file, "rb") as fh:
            mat = mmread(fh).T.tocsr()
    else:
        with open(mtx_file, "rb") as fh:
            mat = mmread(fh).T.tocsr()

    barcodes = pd.read_csv(
        bc_file, sep="\t", header=None, compression="gzip" if _is_gzip(bc_file) else None
    )[0].astype(str).tolist()
    feats_df = pd.read_csv(
        feat_file, sep="\t", header=None, compression="gzip" if _is_gzip(feat_file) else None
    )
    gene_names = feats_df[1].astype(str).tolist() if feats_df.shape[1] >= 2 else feats_df[0].astype(str).tolist()

    # Deduplicate gene symbols by keeping first occurrence
    arr = mat.toarray().astype(np.float32)
    df = pd.DataFrame(arr, index=barcodes, columns=gene_names)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    return df


def load_wu2021_visium_cohort(
    root_dir: str | Path,
    min_spots: int = 200,
) -> list[SlideRecord]:
    """Load extracted Wu et al. (Nat. Genet. 2021) 10x Visium breast cancer dataset.

    Auto-discovers sample directories under ``root_dir`` containing:
      - ``filtered_count_matrices`` / ``filtered_feature_bc_matrix`` (10x MTX or H5)
      - ``spatial/tissue_positions_list.csv`` (or ``*tissue_positions*.csv``)
      - ``spatial/tissue_hires_image.png`` (or full-res ``*.tif`` / ``*.jpg`` / ``*.png``)
      - optional pathologist ``metadata/*metadata.csv``
    """
    root = Path(root_dir)
    # Find all tissue_positions files recursively
    pos_files = sorted(root.rglob("*tissue_positions*.csv"))
    if not pos_files:
        raise FileNotFoundError(f"No Visium tissue_positions CSV files found under {root}")

    records: list[SlideRecord] = []
    seen_ids: set[str] = set()

    for pf in pos_files:
        # Infer sample_id from parent folders (e.g., spatial/CID44971_spatial/tissue_positions_list.csv)
        sample_id = None
        for part in reversed(pf.parts[:-1]):
            cleaned = part.replace("_spatial", "").replace("_filtered_count_matrix", "")
            if any(k in cleaned for k in ("CID", "1142", "1160", "Visium", "FFPE", "V1_")):
                sample_id = cleaned
                break
        if sample_id is None:
            sample_id = pf.parent.parent.name if pf.parent.name == "spatial" else pf.parent.name
        if sample_id in seen_ids:
            continue

        # Always use clean SpaceRanger tissue_hires_image.png (avoids detected_tissue_image.jpg overlay)
        spatial_dir = pf.parent
        sf_file = next(iter(sorted(spatial_dir.glob("*scalefactors*.json"))), None)
        hires_img = next(iter(sorted(spatial_dir.glob("*hires_image*.png"))), None)
        if hires_img is None or sf_file is None:
            continue
        img_path = hires_img

        import json
        with open(sf_file, "r", encoding="utf-8") as f:
            sf = json.load(f)
        scale = float(sf.get("tissue_hires_scalef", 1.0))
        spot_d = float(sf.get("spot_diameter_fullres", 100.0)) * scale
        patch_size = max(48, min(160, int(round(spot_d * 2.5))))

        # Locate matching count matrix directory
        mtx_candidates = [
            p.parent for p in root.rglob("matrix.mtx*") if sample_id in str(p)
        ]
        if not mtx_candidates:
            continue
        cnt_df = _read_10x_mtx(mtx_candidates[0])

        # Parse Visium tissue_positions_list.csv (6 cols: barcode, in_tissue, array_row, array_col, pxl_row, pxl_col)
        pos_df = pd.read_csv(pf, header=None)
        if str(pos_df.iloc[0, 0]).lower() == "barcode":
            pos_df = pd.read_csv(pf)
            pos_df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"][: pos_df.shape[1]]
        else:
            pos_df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"][: pos_df.shape[1]]

        pos_df = pos_df[pos_df["in_tissue"].astype(int) == 1].drop_duplicates("barcode").set_index("barcode")
        common = cnt_df.index.intersection(pos_df.index)
        if len(common) < min_spots:
            continue

        cnt_df = cnt_df.loc[common]
        pos_df = pos_df.loc[common]
        # Note: Visium pxl_col = image X, pxl_row = image Y!
        px = pos_df["pxl_col"].to_numpy(dtype=np.float32) * scale
        py = pos_df["pxl_row"].to_numpy(dtype=np.float32) * scale
        ax = pos_df["array_col"].to_numpy(dtype=np.float32)
        ay = pos_df["array_row"].to_numpy(dtype=np.float32)

        # Optional pathologist annotation CSV (Wu et al. metadata)
        labels = None
        meta_hits = [p for p in root.rglob("*metadata*.csv") if sample_id in p.name]
        if meta_hits:
            mdf = pd.read_csv(meta_hits[0], index_col=0)
            for col in ("Classification", "classification", "cell_type", "annotation", "region"):
                if col in mdf.columns:
                    labels = mdf[col].reindex(common).fillna("undetermined").astype(str).to_numpy()
                    break

        seen_ids.add(sample_id)
        records.append(
            SlideRecord(
                slide_id=sample_id,
                patient_id=f"VISIUM_{sample_id}",
                cohort="Visium_BRCA",
                image_path=img_path,
                pixel_coords=np.column_stack([px, py]),
                array_coords=np.column_stack([ax, ay]),
                counts_df=cnt_df,
                patch_size=patch_size,
                labels=labels,
            )
        )

    records.sort(key=lambda r: r.slide_id)
    return records


def load_valdeolivas_crc_visium_cohort(
    root_dir: str | Path,
    min_spots: int = 200,
) -> list[SlideRecord]:
    """Load Valdeolivas et al. (npj Precision Oncology 2024, Zenodo 7739700) Human CRC 10x Visium cohort.

    Auto-discovers extracted SpaceRanger sample directories (e.g., ``SN048_A121573_Rep1``) containing:
      - ``filtered_feature_bc_matrix/`` (strictly excluding ``raw_feature_bc_matrix/``)
      - ``spatial/tissue_positions_list.csv`` (or ``tissue_positions.csv``)
      - ``spatial/scalefactors_json.json`` and clean ``spatial/tissue_hires_image.png``
      - optional ``Pathologist_Annotations_<slide_id>.csv`` under ``Pathology_SpotAnnotations/``
    Patient IDs are grouped strictly by patient code (e.g., ``A121573`` -> ``CRC_A121573``) so
    technical replicates never leak across train/calibration/test folds.
    """
    import json
    import re

    root = Path(root_dir)
    pos_files = sorted(root.rglob("*tissue_positions*.csv"))
    if not pos_files:
        raise FileNotFoundError(f"No CRC Visium tissue_positions CSV files found under {root}")

    ann_map: dict[str, Path] = {}
    for ap in root.rglob("Pathologist_Annotations_*.csv"):
        key = ap.stem.replace("Pathologist_Annotations_", "")
        ann_map[key] = ap

    records: list[SlideRecord] = []
    seen_ids: set[str] = set()

    for pf in pos_files:
        spatial_dir = pf.parent
        sample_dir = spatial_dir.parent
        slide_id = sample_dir.name
        if slide_id in seen_ids:
            continue

        sf_file = next(iter(sorted(spatial_dir.glob("*scalefactors*.json"))), None)
        hires_img = next(iter(sorted(spatial_dir.glob("*hires_image*.png"))), None)
        mtx_dir = sample_dir / "filtered_feature_bc_matrix"
        if hires_img is None or sf_file is None or not mtx_dir.exists():
            continue

        with open(sf_file, "r", encoding="utf-8") as f:
            sf = json.load(f)
        scale = float(sf.get("tissue_hires_scalef", 1.0))
        spot_d = float(sf.get("spot_diameter_fullres", 100.0)) * scale
        patch_size = max(48, min(160, int(round(spot_d * 2.5))))

        cnt_df = _read_10x_mtx(mtx_dir)
        pos_df = pd.read_csv(pf, header=None)
        if str(pos_df.iloc[0, 0]).lower() == "barcode":
            pos_df = pd.read_csv(pf)
        pos_df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"][: pos_df.shape[1]]
        pos_df = pos_df[pos_df["in_tissue"].astype(int) == 1].drop_duplicates("barcode").set_index("barcode")

        common = cnt_df.index.intersection(pos_df.index)
        if len(common) < min_spots:
            continue

        cnt_df = cnt_df.loc[common]
        pos_df = pos_df.loc[common]
        px = pos_df["pxl_col"].to_numpy(dtype=np.float32) * scale
        py = pos_df["pxl_row"].to_numpy(dtype=np.float32) * scale
        ax = pos_df["array_col"].to_numpy(dtype=np.float32)
        ay = pos_df["array_row"].to_numpy(dtype=np.float32)

        # Group by patient identifier (e.g. SN048_A121573_Rep1 -> CRC_A121573)
        m = re.search(r"(A\d{6})", slide_id)
        patient_id = f"CRC_{m.group(1)}" if m else f"CRC_{slide_id}"

        labels = None
        if slide_id in ann_map:
            adf = pd.read_csv(ann_map[slide_id])
            bc_col = adf.columns[0]
            lbl_col = adf.columns[1]
            adf = adf.drop_duplicates(bc_col).set_index(bc_col)
            raw_lbl = adf[lbl_col].reindex(common).fillna("undetermined").astype(str)
            raw_lbl = raw_lbl.replace({"exclude": "undetermined", "nan": "undetermined", "": "undetermined"})
            labels = raw_lbl.to_numpy()

        seen_ids.add(slide_id)
        records.append(
            SlideRecord(
                slide_id=slide_id,
                patient_id=patient_id,
                cohort="Visium_CRC",
                image_path=hires_img,
                pixel_coords=np.column_stack([px, py]),
                array_coords=np.column_stack([ax, ay]),
                counts_df=cnt_df,
                patch_size=patch_size,
                labels=labels,
            )
        )

    records.sort(key=lambda r: r.slide_id)
    return records
