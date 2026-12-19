# Figures for the report (frozen)

All figures 01-05 come from ONE MATLAB run (GitHub Actions, 19 Dec 2026), so their numbers match:
linear test MSE = 353,919, ridge test MSE = 132,328. Output: `run_report_output.txt`.

| File | Content |
|---|---|
| 01_spectra_by_EC.png | 20 spectra coloured by EC (data) |
| 02_linear_measured_vs_predicted_and_coefficients.png | Linear regression: measured vs predicted + coefficients (split 1) |
| 03_linear_vs_ridge_measured_vs_predicted.png | Measured vs predicted, linear vs ridge |
| 04_coefficients_linear_vs_ridge.png | Coefficients of split 1, linear vs ridge |
| 05_train_vs_test_MSE.png | Train vs test MSE, linear vs ridge |
| 06_ridge_MSE_vs_lambda_innerLOO.png | Step 2c: LOO MSE vs lambda (0.01-10,000), inner-LOO choices |
| 07_rerun_linear_vs_ridge_measured_vs_predicted.png | Same code re-run on another machine: linear 183,690, ridge 132,260 (`run_rerun_output.txt`) |

The `results/` folder is overwritten on every run; this folder is not.
