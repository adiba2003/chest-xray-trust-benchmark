# Towards Trustworthy Chest X-Ray AI: A Benchmark of Explanation Faithfulness, Calibration and Subgroup Fairness under Distribution Shift

A reproducible PyTorch benchmark auditing **predictive discrimination**, **explanation faithfulness**, **post-hoc probability calibration**, **selective deferral**, **intersectional fairness**, and **distribution shift robustness** across CNN and Vision Transformer backbones for Chest X-Ray pneumonia screening.

**Authors:** Syeda Adiba Noshin, Tanvir Ahmed Sifat, A.F.M. Nafi, and Proshanta Saha  
**Affiliation:** Department of Computer Science and Engineering, Bangladesh University of Business and Technology (BUBT), Dhaka, Bangladesh

---

## Key Benchmark Highlights

- **Zero-Leakage Curated Cohorts (`14,125` clean images):**
  - **NIH ChestX-ray14 (`12,639` images / `2,947` patients):** Deduplicated via `pHash` (358 near-duplicates removed) and split strictly at the patient level (`9,033` Train / `1,760` Val / `1,846` Test, zero patient overlap).
  - **Kermany Pediatric Pneumonia (`1,486` external test images):** Audited via MD5 + `pHash` deduplication (4 exact + 10 near-duplicates removed) for cross-hospital domain shift evaluation.
- **Multi-Architecture, Multi-Seed Training (`40` models):**
  - Four backbones (`ResNet50`, `DenseNet121`, `ConvNeXt-Tiny`, `Swin-Tiny`) × 5 seeds (`42, 101, 202, 303, 404`) × 2 preprocessing pipelines (`Standard RGB` and `CLAHE`), trained with `AdamW`, class-weighted `BCEWithLogitsLoss`, cosine annealing (`12` epochs), and mixed precision (`AMP`).
- **Top Discrimination & Deep Ensembles:**
  - Five-seed Deep Ensembles improve AUROC across every family, reaching **`0.7499`** (`DenseNet121`) and **`0.7482`** (`Swin-Tiny`), up from single-model 1,000-bootstrap means (`0.7103` and `0.7098`).
- **Post-Hoc Calibration & Clinical Threshold Warning:**
  - Benchmarks `Temperature Scaling`, `Platt Scaling`, `Vector Scaling`, `Isotonic Regression`, `Group-wise Temperature Scaling`, `MC Dropout`, and `Deep Ensembles`.
  - Demonstrates that prevalence-mapping calibrators (Platt/Vector/Isotonic) lower ECE to `0.0099–0.0207` while collapsing sensitivity near zero if paired with an unadjusted `0.5` cutoff, whereas Temperature Scaling lowers ECE while preserving operating sensitivity.
- **Explainability, Sanity & Shortcut Auditing:**
  - Compares `Grad-CAM`, `Grad-CAM++`, `Integrated Gradients`, `LayerCAM`, `XGrad-CAM`, and a `Random` control via Deletion/Insertion AUC, MoRF–LeRF gap, Gaussian noise stability, border-shortcut attribution share, NIH BBox pointing game, and Adebayo cascading parameter randomization.
  - Non-parametric Friedman omnibus test confirms significant explainer differences ($\chi^2 = 35.01$, $p = 1.498 \times 10^{-6}$), paired with Holm–Bonferroni-adjusted Wilcoxon pairwise tests.
- **Intersectional Fairness & Shift Stress Testing:**
  - Evaluates $\text{Sex} \times \text{Age}$ disparities (exposing elevated underdiagnosis FNR up to `0.7500` in `M_0-17`), external `NIH → Kermany` shift (`Swin-Tiny` `0.7581` vs. `DenseNet121` `0.5896`), NIH hard-negative thoracic pathologies, and multi-severity synthetic image corruptions.

---

## Repository Structure

```text
chest_xray_journal/
├── README.md
├── requirements.txt
├── Journal_All_In_One_Colab.ipynb       # Clean Colab notebook to run end-to-end
├── Journal_Executed_Colab.ipynb         # Executed Colab notebook with saved tables & plots
├── configs/
│   ├── base.yaml                        # Data, image_size (224), batch_size (32), training & eval settings
│   └── journal.yaml                     # Models, seeds, XAI, calibration & shift overrides
├── scripts/
│   └── run_pipeline.py                  # Modular CLI orchestrator (data/train/eval/report)
├── src/
│   ├── config.py                        # YAML configuration loader & path resolver
│   ├── data/                            # kagglehub ingestion, MD5/pHash dedup, patient splits, CLAHE datasets
│   ├── models/                          # timm backbone factory (ResNet50, DenseNet121, ConvNeXt-Tiny, Swin-Tiny) & trainer
│   ├── calibration/                     # Scaling calibrators, ECE/ACE/Brier, MC Dropout, Ensembles & AURC deferral
│   ├── xai/                             # CAMs, Integrated Gradients, faithfulness, stability, shortcuts & Adebayo sanity
│   ├── evaluation/                      # Bootstrap CIs, subgroups, corruptions/shift, Friedman/Wilcoxon & failure taxonomy
│   └── reporting/                       # Publication figure & LaTeX table exporters
└── paper/
    ├── main.tex                         # IEEE two-column manuscript source
    ├── references.bib                   # Bibliography
    ├── Towards_Trustworthy_Chest_XRay_AI.pdf
    └── figures/                         # Publication PDF figures (fig01–fig08)
```

---

## Quick Start

### Option 1: Google Colab (Recommended)
1. Upload or clone this repository into Google Drive (or `/content/chest_xray_journal`).
2. Open [`Journal_All_In_One_Colab.ipynb`](Journal_All_In_One_Colab.ipynb) in Google Colab (T4 GPU runtime).
3. Authenticate Kaggle (when prompted by `kagglehub`) and run the notebook cells sequentially:
   - Setup & Data Audit (`NIH ChestX-ray14` + `Kermany`)
   - Multi-Seed Training (with Drive checkpoint resume)
   - Trustworthiness Evaluation Suite (Calibration, Deferral, XAI, Fairness, Shift)
   - Figures, Qualitative Overlays & LaTeX Table Export
4. To inspect already-completed outputs without re-running GPU training, open [`Journal_Executed_Colab.ipynb`](Journal_Executed_Colab.ipynb).

### Option 2: Local / CLI Execution
```bash
pip install -r requirements.txt

# Run the full pipeline (data -> train -> eval -> report)
python scripts/run_pipeline.py --track journal --stage all

# Or run individual stages
python scripts/run_pipeline.py --track journal --stage data
python scripts/run_pipeline.py --track journal --stage train
python scripts/run_pipeline.py --track journal --stage eval
python scripts/run_pipeline.py --track journal --stage report
```

---

## Paper & Figures
- Manuscript PDF: [`paper/Towards_Trustworthy_Chest_XRay_AI.pdf`](paper/Towards_Trustworthy_Chest_XRay_AI.pdf)
- LaTeX Source: [`paper/main.tex`](paper/main.tex) and [`paper/references.bib`](paper/references.bib)
- High-resolution figures: [`paper/figures/`](paper/figures/) (`fig01`–`fig08`)
