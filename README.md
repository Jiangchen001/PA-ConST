# PA-ConST: Predictability-Aware & Conformalized Virtual Spatial Transcriptomics

Predictability-aware straight-through gradient gating and mean-decorrelated localized spatial conformal calibration for histology-based virtual spatial transcriptomics (H&E-to-ST).

## Multi-Organ & Multi-Platform Verified Results (Strict Patient-Level LOPO CV)
Evaluated across **61 whole-slide H&E-ST sections from 25 human cancer patients (48,436 spatial spots)** spanning **three organs (breast, skin, colorectal)** and **two sequencing platforms (legacy ST and 10x Visium)**, including **20 pathologist-annotated slides**:
- **HER2ST** (Breast Cancer, ST; 8 patients / 36 slides / 13,620 spots / 7 pathologist-labeled; Zenodo `4751624`)
- **cSCC** (Skin SCC, ST; 4 patients / 12 slides / 8,671 spots; NCBI GEO `GSE144240`)
- **Wu2021 Visium\_BRCA** (Breast Cancer, 10x Visium 55 $\mu$m; 6 patients / 6 slides / 15,601 spots / 6 pathologist-labeled; Zenodo `4739739`)
- **Valdeolivas2024 Visium\_CRC** (Primary Human Colorectal Cancer, 10x Visium 55 $\mu$m; 7 patients / 7 slides / 10,544 spots / 7 pathologist-labeled; Zenodo `7739700`)

### Highlights
1. **FM Scaling Ceiling (`Exp. 1`):** Scaling ResNet50 $\rightarrow$ Phikon-v2 (460M tiles) monotonically raises train-fold GMRF-EPS and Q4 (high-EPS) PCC across all 4 cohorts (reaching Top-50 $r=0.406$ on CRC Visium), while Q1 (low-EPS) gains saturate.
2. **Gradient Conflict & 3-Seed Published Baselines (`Exp. 2 / Upgrade 3`):** Q4-vs-Q1 shared-encoder gradient cosine similarity drops to **$-0.185$** (HER2ST), **$-0.465$** (cSCC), and **$-0.146$** (Valdeolivas2024 CRC Visium). Across 3 random seeds at 3,000 HVGs, PA-ConST gating delivers statistically significant Q4 gains as an architecture-agnostic plug-in:
   - vs. SpatialGAT Uniform: $p=4.1\times 10^{-4}$ (HER2ST), $p=3.7\times 10^{-25}$ (cSCC), $p=2.6\times 10^{-7}$ (CRC Visium, Top-50 `0.3923 → 0.4145`)
   - Plugged into **BLEEP** (*NeurIPS* 2023): $p=2.7\times 10^{-62}$ (cSCC), $p=2.4\times 10^{-8}$ (Visium BRCA), $p=3.6\times 10^{-9}$ (Visium CRC)
   - Plugged into **HisToGene-Style Spatial Transformer**: $p=3.1\times 10^{-15}$ (HER2ST, Top-50 `0.3874`), $p=1.4\times 10^{-6}$ (Visium BRCA), lifting CRC Top-50 `0.3973 → 0.4065`
3. **Mean-Decorrelated Uncertainty & Multi-$\alpha$ Conformal Calibration (`Exp. 3 / Upgrade 4`):** Beats Gaussian NLL and **TISSUE** (*Nature Methods* 2024) on **Winkler score across all 4/4 cohorts** (HER2ST `4.053`, cSCC `4.681`, Visium BRCA `3.184`, Visium CRC `3.268`) and achieves top unexpected-error AUROC on HER2ST (`0.598`) and CRC Visium (`0.656`).
4. **Three Real Domain Shifts (`Exp. 4b / Upgrade 4C / CRC 4C`):**
   - Breast $\rightarrow$ Skin ST ($\times 2.29$ OOD): PA-ConST keeps **95.1% coverage** & top AUROC `0.545` (Gaussian NLL drops to `88.3%` & `0.504`).
   - Legacy ST $\rightarrow$ 10x Visium Breast ($\times 2.39$ OOD): PA-ConST keeps **96.3% coverage** & top partial error SCC `+0.058` (Gaussian NLL `84.5%`, TISSUE `86.4%`).
   - Breast $\rightarrow$ Colorectal Cancer 10x Visium ($\times 3.74$ OOD): PA-ConST keeps **98.1% coverage**, top AUROC **`0.653`**, and spot partial SCC **`+0.302`** (Gaussian NLL crashes to `83.4%`, `0.549` AUROC, and `-0.176` spot partial SCC).
5. **Downstream Biology & Scalability (`Exp. 5 / Upgrade 5`):** Cuts tumor-vs-non-tumor DE FDR from **68.2% to 44.1%–46.7%** on HER2ST and from **49.3% to 41.5%–41.9%** on CRC Visium (lifting CRC DE F1 `0.570 → 0.623–0.631`); runs in **0.36–1.23s** (EPS), **1.2–6.3s** (Module A, peak VRAM **159–271 MB** on RTX 4070), and **4.4–8.8s** (Module B+C).

## Installation & Quickstart
```bash
git clone https://github.com/Jiangchen001/PA-ConST.git
cd PA-ConST
pip install -e .
pytest tests/test_core.py -v
```

### Repository Structure
- `pa_const/`: Modular Python package (`eps/`, `data/`, `encoders/`, `models/`, `uncertainty/`, `conformal/`, `evaluation/`)
- `scripts/`: End-to-end reproducible pipelines (`01_extract_features.py` through `06_add_visium_crc.py`)
- `notebooks/quickstart_tutorial.ipynb`: Interactive quickstart walkthrough
- `results/figures/` & `results/tables/`: Publication-ready figures (300-DPI PNG & vector PDF) and verified benchmark CSV tables
- `tests/test_core.py`: Programmatic anti-leakage, EPS, conformal coverage, and baseline smoke tests (`4/4 passed`)

## Citation
If you use **PA-ConST** in your research, please cite:
> Cao Y., Chen X., Yan Y., Tao H., Wei J., Wang F. (2026). *PA-ConST: Predictability-Aware Gradient Gating and Mean-Decorrelated Localized Conformal Calibration for Virtual Spatial Transcriptomics*. GitHub: https://github.com/Jiangchen001/PA-ConST

