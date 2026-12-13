# Linear vs. Ridge vs. Lasso vs. Elastic Net — soil EC from reflectance spectra

Course homework: compare ordinary linear regression with Ridge, Lasso and
Elastic Net under strong multicollinearity, using real data from the
Eshtaol research area (Israel).

- **Predictors (X):** soil reflectance spectra, 450–2400 nm (Savitzky-Golay smoothed)
- **Response (Y):** soil electrical conductivity, EC (µS)
- **Samples:** 5 burnt + 5 unburnt (green) sites × 2 depths (0–5, 5–10 cm) = 20
- **Validation:** Leave-One-Out (train on 19, predict 1, 20 times); hyperparameters
  are tuned by an inner Leave-One-Out on the 19 training samples only.

## Files

| File | What it does |
|---|---|
| `step1_load_data.m` | Reads the spectra and EC, matches them by sample name, builds `X` (20 × 1951) and `Y` (20 × 1). Follows the homework template line by line. |
| `step2_loocv_models.m` | Resamples to every 10 nm (p = 196), runs the LOO loop for OLS, Ridge, Lasso and Elastic Net, prints train/test MSE and plots the results. |

## How to run

1. Clone or download the repository. The data files are included:
   - `burn_green_combined.xlsx` (sheet `SG21_spectra`)
   - `eshtal_soil_analysis.xlsx` (sheet `pH & EC`)
2. In MATLAB, set the repository folder as the current folder and run `step2_loocv_models` (it calls step 1 itself).
   Requires the Statistics and Machine Learning Toolbox (`ridge`, `lasso`).
