"""Unified loaders for HER2ST (8 patients, 36 slides) and cSCC (4 patients, 12 slides).

Both cohorts pair full-resolution H&E histology images with spatial transcriptomics
count matrices and exact spot pixel coordinates; HER2ST additionally provides
board-certified pathologist region annotations on 7 representative slides for
downstream spatial domain clustering (ARI/NMI) and DE-FDR validation.
"""

from __future__ import annotations

import gzip
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SlideRecord:
    slide_id: str
    patient_id: str
    cohort: str
    image_path: Path
    pixel_coords: np.ndarray      # (N, 2) float32 [pixel_x, pixel_y]
    array_coords: np.ndarray      # (N, 2) float32 [array_x, array_y]
    counts_df: pd.DataFrame       # (N, G) raw UMI counts indexed by spot_id
    patch_size: int = 224
    labels: np.ndarray | None = None  # optional pathologist tissue annotations


def _normalize_log1p_cp10k(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Standard Scanpy-style library-size normalization + log1p (matching gao-lab/EPS)."""
    counts = np.asarray(counts, dtype=np.float32)
    totals = counts.sum(axis=1, keepdims=True)
    scale = np.where(totals > 0, target_sum / np.maximum(totals, 1e-8), 0.0)
    return np.log1p(counts * scale).astype(np.float32)


def _find_matching_file(directory: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(directory.rglob(pat))
        if hits:
            return hits[0]
    return None


def load_her2st_cohort(
    root_dir: str | Path,
    min_spots: int = 50,
) -> list[SlideRecord]:
    """Load extracted HER2ST dataset (Andersson et al., Nat. Commun. 2021).

    Expected extracted layout under ``root_dir``:
      - count-matrices/ (files like ``A1.tsv`` or ``A1.tsv.gz``)
      - spot-selections/ (files like ``A1_selection.tsv``)
      - images/ (HE subfolder or ``A1.jpg`` / ``*A1*.jpg``)
      - lbl/ (optional pathologist ``A1_labeled_coordinates.tsv``)
    """
    root = Path(root_dir)
    cnt_dir = root / "count-matrices"
    spot_dir = root / "spot-selections"
    img_dir = root / "images"
    lbl_dir = root / "lbl"

    cnt_files = sorted(list(cnt_dir.rglob("*.tsv")) + list(cnt_dir.rglob("*.tsv.gz")))
    if not cnt_files:
        raise FileNotFoundError(f"No HER2ST count matrices found under {cnt_dir}")

    records: list[SlideRecord] = []
    for cf in cnt_files:
        name = cf.name
        slide_id = name.replace(".tsv.gz", "").replace(".tsv", "")
        # HER2ST slide IDs are like A1..A6, B1..B6, C1..C6, D1..D6, E1..E3, F1..F3, G1..G3, H1..H3
        patient_id = slide_id[0]

        spot_file = _find_matching_file(
            spot_dir,
            [f"{slide_id}_selection.tsv", f"{slide_id}_selection.tsv.gz", f"*{slide_id}*.tsv*"],
        )
        img_file = _find_matching_file(
            img_dir,
            [
                f"**/HE/{slide_id}.jpg",
                f"**/HE/{slide_id}.png",
                f"**/HE/{patient_id}/{slide_id}/*.jpg",
            ],
        )
        if spot_file is None or img_file is None:
            continue

        cnt_df = pd.read_csv(cf, sep="\t", index_col=0)
        sel_df = pd.read_csv(spot_file, sep="\t")

        # Align spots via "x" and "y" integer array coordinates ("{x}x{y}" index in HER2ST)
        if "x" in sel_df.columns and "y" in sel_df.columns:
            sel_df["spot_key"] = sel_df["x"].round().astype(int).astype(str) + "x" + sel_df["y"].round().astype(int).astype(str)
            sel_df = sel_df.drop_duplicates(subset="spot_key").set_index("spot_key")
        else:
            sel_df = sel_df.set_index(sel_df.columns[0])

        common = cnt_df.index.intersection(sel_df.index)
        if len(common) < min_spots:
            continue

        cnt_df = cnt_df.loc[common]
        sel_df = sel_df.loc[common]

        px = sel_df["pixel_x"].to_numpy(dtype=np.float32)
        py = sel_df["pixel_y"].to_numpy(dtype=np.float32)
        ax = sel_df["x"].to_numpy(dtype=np.float32) if "x" in sel_df.columns else px
        ay = sel_df["y"].to_numpy(dtype=np.float32) if "y" in sel_df.columns else py

        # Estimate physical spot spacing to choose clean patch size (default ~224 px)
        labels = None
        lbl_file = _find_matching_file(lbl_dir, [f"{slide_id}_labeled_coordinates.tsv"])
        if lbl_file is not None and lbl_file.exists():
            ldf = pd.read_csv(lbl_file, sep="\t")
            if {"x", "y", "label"}.issubset(ldf.columns):
                ldf = ldf.dropna(subset=["x", "y"])
                ldf["spot_key"] = ldf["x"].round().astype(int).astype(str) + "x" + ldf["y"].round().astype(int).astype(str)
                lmap = ldf.drop_duplicates("spot_key").set_index("spot_key")["label"]
                labels = lmap.reindex(common).fillna("undetermined").astype(str).to_numpy()

        records.append(
            SlideRecord(
                slide_id=slide_id,
                patient_id=f"HER2_{patient_id}",
                cohort="HER2ST",
                image_path=img_file,
                pixel_coords=np.column_stack([px, py]),
                array_coords=np.column_stack([ax, ay]),
                counts_df=cnt_df,
                patch_size=224,
                labels=labels,
            )
        )

    records.sort(key=lambda r: r.slide_id)
    return records


def load_cscc_cohort(
    root_dir: str | Path,
    min_spots: int = 50,
) -> list[SlideRecord]:
    """Load cSCC dataset from NCBI GEO GSE144240 (Ji et al., Cell 2020; 4 patients, 12 slides)."""
    root = Path(root_dir)
    img_out_dir = root / "images_unzipped"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    st_files = sorted(root.glob("*_stdata.tsv.gz"))
    if not st_files:
        raise FileNotFoundError(f"No cSCC *_stdata.tsv.gz files found under {root}")

    records: list[SlideRecord] = []
    for cf in st_files:
        # Example: GSM4284316_P2_ST_rep1_stdata.tsv.gz
        stem = cf.name.replace("_stdata.tsv.gz", "")
        parts = stem.split("_")
        gsm = parts[0]
        tag = "_".join(parts[1:])  # P2_ST_rep1
        patient = parts[1]         # P2

        spot_file = root / f"{gsm}_spot_data-selection-{tag}.tsv.gz"
        img_gz = root / f"{gsm}_{tag}.jpg.gz"
        img_jpg = img_out_dir / f"{gsm}_{tag}.jpg"
        if not spot_file.exists() or not img_gz.exists():
            continue

        if not img_jpg.exists() or img_jpg.stat().st_size < 1000:
            with gzip.open(img_gz, "rb") as f_in, open(img_jpg, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

        # In GSE144240, rows are genes and columns are spot coords ("x"x"y") OR vice-versa.
        raw_df = pd.read_csv(cf, sep="\t", index_col=0)
        sel_df = pd.read_csv(spot_file, sep="\t")
        sel_df["spot_key"] = (
            sel_df["x"].round().astype(int).astype(str)
            + "x"
            + sel_df["y"].round().astype(int).astype(str)
        )
        sel_df = sel_df.drop_duplicates(subset="spot_key").set_index("spot_key")

        # Detect orientation automatically
        row_match = len(raw_df.index.intersection(sel_df.index))
        col_match = len(raw_df.columns.intersection(sel_df.index))
        cnt_df = raw_df.T if col_match > row_match else raw_df

        common = cnt_df.index.intersection(sel_df.index)
        if len(common) < min_spots:
            continue

        cnt_df = cnt_df.loc[common]
        sel_df = sel_df.loc[common]

        px = sel_df["pixel_x"].to_numpy(dtype=np.float32)
        py = sel_df["pixel_y"].to_numpy(dtype=np.float32)
        ax = sel_df["x"].to_numpy(dtype=np.float32)
        ay = sel_df["y"].to_numpy(dtype=np.float32)

        records.append(
            SlideRecord(
                slide_id=tag,
                patient_id=f"cSCC_{patient}",
                cohort="cSCC",
                image_path=img_jpg,
                pixel_coords=np.column_stack([px, py]),
                array_coords=np.column_stack([ax, ay]),
                counts_df=cnt_df,
                patch_size=224,
                labels=None,
            )
        )

    records.sort(key=lambda r: r.slide_id)
    return records


def prepare_cohort_matrices(
    records: list[SlideRecord],
    n_top_genes: int = 1000,
    min_slide_fraction: float = 0.8,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, str]]:
    """Select shared top variable expressed genes and return log1p-CP10K expression per slide.

    Returns:
        gene_names: List of ``n_top_genes`` selected genes.
        expr_by_slide: Mapping ``slide_id -> (n_spots, n_top_genes)`` float32 log1p-CP10K.
        slide_to_patient: Mapping ``slide_id -> patient_id``.
    """
    n_slides = len(records)
    gene_counts: dict[str, int] = {}
    for r in records:
        for g in r.counts_df.columns:
            gene_counts[g] = gene_counts.get(g, 0) + 1

    min_presence = max(1, int(np.ceil(n_slides * min_slide_fraction)))
    shared_genes = sorted([g for g, c in gene_counts.items() if c >= min_presence])
    if len(shared_genes) < n_top_genes:
        shared_genes = sorted(gene_counts.keys(), key=lambda g: (-gene_counts[g], g))[: max(n_top_genes, len(shared_genes))]

    # Normalize each slide on its full library size first, then slice shared_genes
    norm_per_slide: dict[str, np.ndarray] = {}
    gene_var_sum = np.zeros(len(shared_genes), dtype=np.float64)
    gene_mean_sum = np.zeros(len(shared_genes), dtype=np.float64)

    for r in records:
        df_re = r.counts_df.reindex(columns=shared_genes, fill_value=0.0)
        # Preserve original library size using full raw counts
        full_totals = r.counts_df.to_numpy(dtype=np.float32).sum(axis=1, keepdims=True)
        raw_sub = df_re.to_numpy(dtype=np.float32)
        scale = np.where(full_totals > 0, 1e4 / np.maximum(full_totals, 1e-8), 0.0)
        log_expr = np.log1p(raw_sub * scale).astype(np.float32)
        norm_per_slide[r.slide_id] = log_expr
        gene_var_sum += log_expr.var(axis=0)
        gene_mean_sum += log_expr.mean(axis=0)

    # Filter out near-silent genes and rank by mean cross-slide variance (classic HVG criterion)
    mean_expr = gene_mean_sum / n_slides
    mean_var = gene_var_sum / n_slides
    expressed = mean_expr > 0.05
    score = np.where(expressed, mean_var, -1.0)
    top_idx = np.argsort(-score)[: min(n_top_genes, len(shared_genes))]
    selected_genes = [shared_genes[i] for i in top_idx]

    expr_by_slide = {sid: mat[:, top_idx].astype(np.float32) for sid, mat in norm_per_slide.items()}
    slide_to_patient = {r.slide_id: r.patient_id for r in records}
    return selected_genes, expr_by_slide, slide_to_patient
