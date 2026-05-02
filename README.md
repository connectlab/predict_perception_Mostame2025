# Forecasting Perception from Pre-stimulus Connectivity (Analysis Code)

This repository contains analysis code for the study:  
**“Forecasting Perception Before It Happens: Context-Specific Connectivity Patterns Predict Perceptual Outcomes”**  
bioRxiv: https://www.biorxiv.org/content/10.1101/2025.03.06.641785v1

The project investigates whether **pre-stimulus (ongoing) functional connectivity** can predict **trial-by-trial perceptual outcomes** across three tasks (visual ambiguity, motion detection, auditory detection).

## Overview

- Extracts **pre-stimulus connectome features** (Power atlas)
- Trains **SVM (RBF kernel)** models to predict perceptual outcomes
- Uses **repeated cross-validation (train/test splits)** with feature selection
- Generates **subject-level edge-wise predictiveness maps**
- Tests **cross-task differences** in predictive edges using edge-wise ANOVA and post-hoc comparisons
- Includes a **covariate-controlled analysis** (age, sex) for robustness

Key finding: predictive connections are largely **task-specific**, with minimal overlap across tasks.

## Repository Structure

| File | Description |
|------|-------------|
| `Main_crossvalidate_script.py` | Main analysis pipeline. Runs prediction and generates subject-level edge-wise predictiveness values used for downstream analysis. |
| `functions.py` | Helper functions for preprocessing, feature handling, and evaluation. |
| `Extract_Fmaps.R` | Performs edge-wise cross-task statistical tests on predictiveness maps (ANOVA + Tukey post-hoc) to identify task-specific predictive edges. |
| `Extract_Fmaps_WithCovariates.R` | Supplementary version including covariates (e.g., age, sex) to test for cohort-driven effects. |
| `test_bench.ipynb` | Exploratory analysis and testing (not part of the main pipeline). |

## Usage

1. Prepare input data consistent with the expected format  
2. Run:
   - `Main_crossvalidate_script.py`  
3. Run:
   - `Extract_Fmaps.R` *(or `_WithCovariates` version for supplementary analysis)*

Adjust file paths and environment-specific parameters as needed.

## Data

This repository does **not** include raw or processed neuroimaging data.  
Data access details are provided in the associated paper and linked public repositories.

## Citation

If you use this code, please cite:

- Preprint:  
  Mostame et al. (2025). *Forecasting Perception Before It Happens: Context-Specific Connectivity Patterns Predict Perceptual Outcomes*.  
  bioRxiv. https://www.biorxiv.org/content/10.1101/2025.03.06.641785v1  

- If/when published, please cite the **peer-reviewed version** in addition to (or instead of) the preprint.

## Disclaimer

This is **research code** provided for transparency and reproducibility.  
It is not optimized or maintained as a production software package.

## Contact

Parham Mostame  
mostame2@illinois.edu