# PA-ConST

Predictability-aware gradient gating and zero-shrinkage empirical conformal calibration for virtual spatial transcriptomics. This repository contains the **1.1.1 fused analysis** (`results/revision`, `scripts/07`–`20`). The original v1.0.0 release is retained for provenance.

## Key highlights

Across 65 whole-slide sections from 29 cancer patients (52,017 spots; 25 internal donors across HER2ST, cSCC, Wu2021 Visium BRCA, and Valdeolivas2024 Visium CRC, plus 4 external breast specimens from GSE243022), every outer fold selects genes exclusively inside outer training, fits risk weights inside an inner auxiliary fold (zero calibration-label leakage), and evaluates donor-level contrasts:

- **Prospective EPS-50 gains**: Straight-through EPS gradient gating improves training-selected `EPS-50` Pearson $r$ in **22/25 donors** at 3,000 HVGs ($+0.0231$, Holm-adjusted donor sign-flip $P=0.0214$; internal `CV-50` $+0.0241$, $P=0.0091$), outperforms Uniform, PCGrad, GradNorm, random/shuffled gates, and ordinary loss weighting while preserving low-EPS output heads (Q1 $0.0485$ vs. $0.0009$ for loss weighting), and lifts **4/4 cohorts** in the 65-epoch regime as well as **7/7 CRC donors** on Spatial Transformer.
- **Zero-shrinkage excess-OOD & soft-RBF calibration**: Anchoring one-sided excess OOD to unlabeled calibration embeddings (`pa_const.intervals.safe_scales` + `soft_rbf_halfwidths`) yields **$5.6\times$ higher spot-level mean-controlled error correlation** than parametric Gaussian NLL ($+0.104$ vs. $+0.018$), maintains safe coverage on Breast $\rightarrow$ CRC ($92.9\%$ vs. $84.4\%$ NLL), Breast $\rightarrow$ Skin ($97.2\%$), and ST $\rightarrow$ Visium ($97.8\%$), and recovers external GSE243022 coverage from $72.0\%$ to **$81.9\%$** (vs. $80.7\%$ SplitCP, spot partial SCC $+0.137$ vs. $-0.031$ NLL).
- **Downstream DE precision**: EPS/Joint top-25% filtering reduces empirical FDP across 20 pathologist-annotated slides ($58.5\% \rightarrow 50.0\%$) and outperforms random, mean, and variance filters at matched budgets.

**Legacy analyses.** Scripts 00–06, `configs/default.yaml`, `results/tables`, and `results/figures` document v1.0.0 (archived at `10.5281/zenodo.25609453`). Use `scripts/07`–`20` and `results/revision` for the latest analyses.

## Installation and quick checks

Use Python 3.11 and a compatible PyTorch/CUDA build. From the repository root run

```sh
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
python scripts/check_release.py
```

[The notebook](notebooks/quickstart_tutorial.ipynb) runs on synthetic data and the published summary files. It does not require a GPU, donor files or remote downloads. [The release checks](scripts/check_release.py) recompute patient-level differences and inspect the fold manifests without training.

## Reproduction from study archives

Use a clean working tree with space for dense slide matrices. Only load trusted local caches. Raw inputs and image embeddings are excluded from Git. Original studies govern their use. The full study was run on Windows with a CUDA-enabled RTX 4070 Laptop GPU. A CUDA environment is required for the supplied extraction and profiling scripts. See [the recorded package versions](environment-revision.txt). Model weights are fetched by timm and Hugging Face on first use. Licenses and access conditions are set by each source.

| Directory under data/raw | Source | Expected input |
|---|---|---|
| her2st | [HER2ST](https://zenodo.org/records/4751624) | Extract count-matrices, spot-selections, images and place the labeled coordinates from meta in lbl. Retain the HE image tree. |
| cscc | [GSE144240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240) | Extract the series tar into this directory. Keep individual compressed spot, count and image files. |
| visium_brca | [Wu et al.](https://zenodo.org/records/4739739) | Extract spatial, filtered_count_matrices and metadata under the matching subdirectories. |
| visium_crc/extracted | [Valdeolivas et al.](https://zenodo.org/records/7739700) | Extract the sample directories, filtered matrices, spatial images and Pathology_SpotAnnotations. |
| external | [GSE243022](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243022/suppl/GSE243022_RAW.tar) | Keep GSE243022_RAW.tar intact. |

Run the following commands in order from the root. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 2 for the reference configuration. Study scripts share intermediate files under data/revision. Start with a fresh cache when changing any inputs, model settings or analysis logic. Scripts 08 and 12 resume completed folds and dependent steps wait for upstream artifacts. For a fresh environment, script 07 builds missing metadata and image embeddings from raw data. The study used cached frozen embeddings and verified spot coordinates before rebuilding the expression matrices.

```sh
python scripts/07_slide_data.py
python scripts/08_benchmark.py
python scripts/09_controls.py
python scripts/09_controls.py arch
python scripts/10_external.py
python scripts/11_risk.py
python scripts/12_intervals.py
python scripts/13_biology.py
python scripts/14_statistics.py
python scripts/15_figures.py
python scripts/16_budget.py
python scripts/17_tables.py
python scripts/18_profile.py
python scripts/19_fused_eval.py
python scripts/20_fused_figures.py
python scripts/check_release.py
```

Small numerical differences can arise from GPU kernels and library versions. Times depend on hardware and concurrency. The profile separately measures a single image-to-interval fold. Scripts 07–18 use the revised implementations in pa_const/revision.py, matched.py and intervals.py. For the revised localized estimator use intervals.local_weights and intervals.halfwidths. The older LocalizedSpatialConformal class clusters query spots and is retained for API compatibility.

## Reading results

- [Panel ranks](results/revision/panels.csv), [donor splits](results/revision/splits.csv), [training scores](results/revision/scores.csv) and [patient contrasts](results/revision/inference.csv) record the complete analysis. A positive difference is gated minus uniform. Higher RMSE is worse.
- eps50 uses training EPS. cv50 uses inner Ridge validation on the outer training panel. oracle50 requires test outcomes and is descriptive only.
- [Intervals](results/revision/intervals.csv) distinguish nominal target from achieved coverage. width90 and coverage3 are retrospective matched diagnostics. [Transfers](results/revision/transfer.csv) use one source fold with no target expression used to fit models.
- [Discovery agreement](results/revision/discovery.csv) compares predicted calls with a fixed measured reference. The fdp column is empirical disagreement, not a theoretical false discovery guarantee. The joint method uses EPS and relative interval width.
- Source and summary data are for research use. No clinical validation is implied.

