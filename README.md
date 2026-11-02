# Behavioral Biometric Authenticator via Keystroke Dynamics & C Edge Transpilation

![Language](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Edge Runtime](https://img.shields.io/badge/Edge%20Runtime-Native%20C99-00599C.svg)
![Architecture](https://img.shields.io/badge/Architecture-Split--Compute%20Transpiler-success.svg)
![Domain](https://img.shields.io/badge/Security-Behavioral%20Biometrics-critical.svg)

A low-resource, continuous behavioral biometric authentication engine that verifies user identity by analyzing habitual typing rhythms. This system defends against brute-force, dictionary, and physical shoulder-surfing attacks by verifying **how** a passcode is typed rather than relying solely on the characters entered.

To make behavioral biometrics viable on constrained edge and IoT hardware, the architecture separates **$O(d^3)$ offline statistical calibration in Python** from **zero-dependency $O(d^2)$ real-time inference in native C**, transpiling trained covariance and fuzzy parameters into a **2.5 KB static C header (`biometric_weights.h`)**.

---

## Key Highlights

- **Zero-Hardware Biometrics:** Captures sub-millisecond `KeyDown` and `KeyUp` hardware interrupts purely in software without specialized sensors.
- **Non-Parametric Outlier Filtering:** Strips corrupted attempts (Backspace resets) and filters erratic pauses using percentile-trimmed median and standard deviation bounds ($[\mu_i - k\sigma_i, \mu_i + k\sigma_i]$).
- **Laplace-Distribution Hybrid Metric:** Pairs Mahalanobis covariance whitening ($\Phi = S^{-1/2}$) with the $L_1$ Manhattan distance norm to decouple correlated features while preventing single-key pauses from inflating error quadratically.
- **3-Model Score-Level Fuzzy Fusion:** Combines a **Hybrid Mahalanobis-Manhattan 1-NN Classifier**, a **Statistical Distance-to-Median (MMD) Anomaly Detector**, and a **Cauchy Fuzzy Membership** function into a unified confidence score in $[0, 1]$.
- **2.5 KB Edge Weight Transpilation:** Compiles calibrated templates and matrices into a standalone native C executable (`edge_auth.exe`) with 1:1 floating-point parity against the Python research engine.

---

## System Architecture

```text
[Stage 1: Keystroke Acquisition]
   Passcode: ".tie5Roanl" (10 chars forcing Shift, numbers, and punctuation transitions)
   Extracts 4 Timing Latencies (ms):
   ├── Dwell Time  (DU) : KeyDown -> KeyUp hold duration
   ├── Flight Time (UD) : KeyUp   -> Next KeyDown interval
   ├── Flight Time (DD) : KeyDown -> Next KeyDown digraph latency
   └── Flight Time (UU) : KeyUp   -> Next KeyUp digraph latency
          │
          ▼
[Stage 2: Offline Python Calibration (train_and_transpile.py)]
   ├── Outlier Filter : Trims top/bottom 5% & drops vectors outside [μ_i - 2.5σ_i, μ_i + 2.5σ_i]
   ├── Model 1 (Hybrid L1) : Computes Covariance S and whitening transform Φ = S^(-1/2)
   ├── Model 2 (MMD)       : Computes feature-wise Median and Standard Deviation vectors
   └── Model 3 (Cauchy)    : Computes feature-wise Mean centroid vector
          │
          ▼
[Stage 3: Static Weight Transpilation (biometric_weights.h)]
   Serializes PHI_MATRIX[4][4], TRANS_TEMPLATES[26][4], MEDIAN_VEC[4], MEAN_VEC[4], STD_VEC[4]
   and Leave-One-Out (LOO) thresholds into read-only C float arrays (2,573 bytes)
          │
          ▼
[Stage 4: Native C Edge Runtime (edge_auth.exe)]
   ├── Projects incoming attempt into decorrelated space: x' = x * Φ
   ├── Evaluates Fuzzy Memberships μ_1 (Hybrid L1), μ_2 (MMD), and μ_3 (Cauchy)
   └── Score-Level Fusion: Fused = (μ_1 + μ_2 + μ_3) / 3  ──►  GRANTED if Fused >= 0.50
Mathematical Methodology
1. Non-Parametric Outlier Removal
Keystroke dynamics data contains heavy noise from transient pauses. During one-class enrollment, each feature column 
i is sorted, the upper and lower 
p=5% percentiles are excluded, and the trimmed median 
μ 
i
​
  and standard deviation 
σ 
i
​
  are calculated. Any enrollment attempt falling outside the interval:

[μ 
i
​
 −kσ 
i
​
 ,μ 
i
​
 +kσ 
i
​
 ]
is discarded prior to covariance estimation, preventing corrupted samples from skewing the user template.

2. Hybrid Mahalanobis–Manhattan (
L 
1
​
 ) Transformation
Keystroke timing features exhibit strong cross-correlation and large scale differences between dwell times (~100 ms) and flight times (~500 ms). While Euclidean (
L 
2
​
 ) and standard Mahalanobis metrics square component errors—causing minor typing hiccups to trigger false rejections—the hybrid metric first whitens and decouples the feature space via the inverse principal square root of the covariance matrix 
S:

Φ=S 
−1/2
 ,x 
′
 =Φx
In this decorrelated space, the classifier computes the 1-Nearest Neighbor Manhattan (
L 
1
​
 ) distance, which models a heavy-tailed multivariate symmetric Laplace distribution:

d 
hybrid
​
 (x,y)= 

​
 S 
−1/2
 (x−y) 

​
  
1
​
 
3. Leave-One-Out (LOO) Dynamic Thresholding
Because real-world authentication is a one-class classification problem where imposter rhythms are unknown at sign-up, the engine calibrates its decision boundary 
τ 
hybrid
​
  via Leave-One-Out cross-validation across the 
N cleaned enrollment vectors, applying a 25% safety margin above the user's maximum natural variance.

4. Three-Model Fuzzy Score-Level Fusion
To tolerate natural human behavioral drift (fatigue, drowsiness, or stress) while strictly blocking imposters, raw anomaly distances are mapped into normalized 
[0,1] fuzzy membership degrees and averaged:

Fuzzy Matrix 1 (Hybrid 
L 
1
​
  Membership):

μ 
1
​
 (x)=exp(−ln(2)⋅ 
τ 
hybrid
​
 
d 
hybrid
​
 (x)
​
 )
Fuzzy Matrix 2 (Statistical Distance-to-Median MMD Membership):

μ 
2
​
 (x)=exp(−ln(2)⋅ 
τ 
MMD
​
 
d 
MMD
​
 (x)
​
 ),d 
MMD
​
 (x)= 
d
1
​
  
j=1
∑
d
​
  
σ 
j
​
 
∣x 
j
​
 −median 
j
​
 ∣
​
 
Fuzzy Matrix 3 (Cauchy Bell-Curve Membership):

μ 
3
​
 (x)= 
d
1
​
  
j=1
∑
d
​
  
1+( 
τ 
Cauchy
​
 ⋅σ 
j
​
 
x 
j
​
 − 
x
ˉ
  
j
​
 
​
 ) 
2
 
1
​
 
The final authentication decision is governed by the arithmetic mean 
μ 
fused
​
 = 
3
1
​
 (μ 
1
​
 +μ 
2
​
 +μ 
3
​
 ) against a crisp pass mark of 0.50 (the exact mathematical boundary where 
d=τ).

Experimental Benchmark & Results
Calibrating on 30 enrollment attempts of .tie5Roanl retains 26 clean templates (TAU_HYBRID = 4.5309, TAU_MMD = 2.9415) and achieves exact floating-point parity between the Python research pipeline and the compiled C binary:

Test ScenarioInput Vector [Dwell, UD, DD, UU] (ms)μ 
1
​
  (Hybrid L 
1
​
 )μ 
2
​
  (MMD Median)μ 
3
​
  (Cauchy)Fused ScoreVerdict
Enrolled Genuine User[101.96, 503.42, 579.43, 577.07]0.70260.86090.93880.8341GRANTED
Fatigued Genuine User[112.50, 610.00, 715.00, 710.00]0.70920.69510.69130.6986GRANTED
External Imposter Attack[165.00, 920.00, 1120.00, 1115.00]0.09490.32250.17650.1980DENIED
Visualizations
3-Model Fuzzy Score-Level Fusion Chart: See fuzzy_fusion_results.png

Live Keyprint Profile Visualization: See visualizations/live_keyprint.png

Repository Structure
Plaintext
Biometric-Authenticator/
├── train_and_transpile.py       # Offline Python calibration, 3-model fuzzy fusion & C transpiler
├── biometric_weights.h          # Auto-generated 2.5 KB static C float arrays & thresholds
├── edge_auth.c                  # Standalone native C edge inference engine + Windows API live capture
├── collect_data.py              # Zero-dependency Windows hardware timer keystroke collector
├── fuzzy_fusion_results.png     # Generated benchmark plot of the 3 fuzzy matrices & fused scores
├── src/                         # Web application & modular Python pipeline
│   ├── app.py                   # Flask backend API server
│   ├── auth.py                  # Core authentication module
│   ├── collector.py             # Keystroke event parser & feature extractor
│   ├── Visual.py                # Biometric keyprint plotting utilities
│   ├── data-acquisition.json    # Raw timestamp schema
│   ├── keystroke-Manshi-S1.json # Enrolled user session dataset
│   └── keystroke-Imposter1-S1.json # Imposter evaluation dataset
├── templates/
│   └── index.html               # Web enrollment & login interface
└── visualizations/
    └── live_keyprint.png        # Generated biometric keyprint signature
Quickstart & Usage
1. Calibrate & Transpile Weights (Python)
Requires numpy (and optionally scipy and matplotlib for plotting):

PowerShell
python train_and_transpile.py
2. Compile & Run the C Edge Engine
Compile edge_auth.c alongside the generated biometric_weights.h using GCC (MinGW-w64):

PowerShell
gcc edge_auth.c -o edge_auth.exe -O2
.\edge_auth.exe
3. Test Custom Vectors or Live Keyboard Input on CLI
Evaluate any custom 4-feature vector [Dwell, UD, DD, UU] in milliseconds:

PowerShell
.\edge_auth.exe 103.5 495.0 585.0 580.0
Or trigger Live Hardware Capture Mode (uses Windows QueryPerformanceCounter & GetAsyncKeyState to time your live typing of .tie5Roanl):

PowerShell
.\edge_auth.exe --live
Academic References
Hybrid Mahalanobis–Manhattan Distance & Outlier Filtering: Y. Zhong, Y. Deng, and A. K. Jain, "Keystroke Dynamics for User Authentication," IEEE Computer Society Conference on Computer Vision and Pattern Recognition Workshops (CVPRW), 2012.

Feature Extraction & Multi-Class Behavioral Biometrics: S. Krishnamoorthy, L. Rueda, S. Saad, and H. Elmiligi, "Identification of User Behavioral Biometrics for Authentication Using Keystroke Dynamics and Machine Learning," Proceedings of the 2018 International Conference on Biometric Engineering and Applications (ICBEA), 2018.

CMU Keystroke Dynamics Benchmark Dataset: K. S. Killourhy and R. A. Maxion, "Comparing Anomaly Detectors for Keystroke Dynamics," IEEE/IFIP International Conference on Dependable Systems & Networks (DSN), 2009.
