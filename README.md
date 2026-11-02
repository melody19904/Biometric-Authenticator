# Edge-Transpiled Behavioral Biometric Authenticator

A low-resource keystroke dynamics authentication engine combining a **Laplace-Distribution Hybrid Mahalanobis-Manhattan ($L_1$) Classifier**, a **Statistical Distance-to-Median (MMD) Anomaly Detector**, and **Cauchy Fuzzy Logic** via **Score-Level Fusion**.

## Key Features
- **Outlier-Resistant Preprocessing:** Percentile-trimmed median and standard deviation filtering ($[\mu_i - k\sigma_i, \mu_i + k\sigma_i]$).
- **Covariance Whitening ($\Phi = S^{-1/2}$):** Decouples correlated keystroke latency features (`Dwell`, `Up-Down`, `Down-Down`, `Up-Up`).
- **3-Model Fuzzy Score-Level Fusion:** Mitigates false rejections during user fatigue while strictly blocking imposters.
- **Zero-Dependency C Weight Transpilation:** Exports calibrated Python matrices into a 2.5 KB static C header (`biometric_weights.h`) compiled into a native executable (`edge_auth.exe`).

## Quickstart (Windows PowerShell)
```powershell
python train_and_transpile.py
gcc edge_auth.c -o edge_auth.exe -O2
.\edge_auth.exe
.\edge_auth.exe --live
