import os
import numpy as np

# 30 Enrollment Attempts of ".tie5Roanl" [Dwell, Up-Down, Down-Down, Up-Up] in ms
RAW_TRAINING_DATA = np.array([
    [ 90.64,  630.80,  725.10,  723.20],
    [106.82,  538.40,  649.20,  642.50],
    [104.73, 1071.00, 1180.80, 1178.00],
    [109.91,  593.60,  708.70,  702.20],
    [ 89.08,  774.92,  867.83,  864.92],
    [ 95.36,  371.50,  470.00,  469.10],
    [101.36,  602.30,  706.40,  708.20],
    [ 98.18,  269.50,  372.80,  369.20],
    [ 95.91,  264.20,  364.90,  363.30],
    [ 98.36,  278.50,  381.40,  374.40],
    [106.27,  234.40,  345.50,  344.90],
    [114.45,  183.80,  305.90,  295.30],
    [102.86,  973.67,  996.23, 1003.23],
    [103.55,  274.50,  384.50,  377.60],
    [122.27,  217.50,  345.20,  339.80],
    [ 95.84,  460.58,  557.75,  556.50],
    [122.91,  301.30,  429.60,  423.70],
    [122.27, 2090.20, 2215.20, 2207.20],
    [104.79,  526.75,  591.31,  588.62],
    [112.82,  207.90,  323.10,  318.90],
    [ 98.09,  583.30,  686.90,  675.10],
    [116.18,  291.40,  414.40,  404.70],
    [100.33,  387.10,  449.82,  445.18],
    [100.76,  426.19,  530.25,  524.88],
    [102.27,  421.20,  528.30,  523.30],
    [ 83.62,  407.75,  494.42,  493.08],
    [ 91.77,  342.05,  414.67,  411.62],
    [106.73,  464.30,  577.50,  569.10],
    [ 96.33,  300.57,  399.57,  399.21],
    [117.80, 1244.30, 1362.10, 1396.89]
], dtype=np.float64)

def inv_sqrt_matrix(cov):
    try:
        from scipy.linalg import fractional_matrix_power
        return np.real(fractional_matrix_power(cov, -0.5))
    except ImportError:
        vals, vecs = np.linalg.eigh(cov)
        inv_sqrt_vals = 1.0 / np.sqrt(np.maximum(vals, 1e-12))
        return vecs @ np.diag(inv_sqrt_vals) @ vecs.T

class FuzzyBiometricTranspiler:
    def __init__(self, raw_data, p_trim=5.0, k_std=2.5):
        self.raw_data = np.array(raw_data, dtype=np.float64)
        self.p_trim = p_trim
        self.k_std = k_std
        self.clean_data = self._remove_outliers(self.raw_data)
        self.calibrate()

    def _remove_outliers(self, data):
        n_cols = data.shape[1]
        valid_mask = np.ones(len(data), dtype=bool)
        for col in range(n_cols):
            vals = data[:, col]
            low_p = np.percentile(vals, self.p_trim)
            high_p = np.percentile(vals, 100.0 - self.p_trim)
            trimmed = vals[(vals >= low_p) & (vals <= high_p)]
            med = np.median(trimmed)
            std = np.std(trimmed)
            valid_mask &= (vals >= (med - self.k_std * std)) & (vals <= (med + self.k_std * std))
        cleaned = data[valid_mask]
        print(f"[PREPROCESSOR] Retained {len(cleaned)}/{len(data)} clean vectors (Dropped {len(data)-len(cleaned)} outliers).")
        return cleaned

    def calibrate(self):
        cov_matrix = np.cov(self.clean_data, rowvar=False)
        self.phi = inv_sqrt_matrix(cov_matrix)
        self.trans_templates = np.matmul(self.clean_data, self.phi)

        loo_dists = []
        for i in range(len(self.trans_templates)):
            test_v = self.trans_templates[i]
            rest_v = np.delete(self.trans_templates, i, axis=0)
            dists = np.abs(rest_v - test_v).sum(axis=1)
            loo_dists.append(np.min(dists))
        self.tau_hybrid = float(np.max(loo_dists) * 1.25)

        self.median_vec = np.median(self.clean_data, axis=0)
        self.std_vec = np.std(self.clean_data, axis=0) + 1e-6
        mmd_scores = np.mean(np.abs(self.clean_data - self.median_vec) / self.std_vec, axis=1)
        self.tau_mmd = float(np.max(mmd_scores) * 1.25)

        self.mean_vec = np.mean(self.clean_data, axis=0)
        self.tau_cauchy = 2.0
        print(f"[CALIBRATED] Hybrid Threshold: {self.tau_hybrid:.4f} | MMD Threshold: {self.tau_mmd:.4f}")

    def compute_fuzzy_scores(self, x):
        x = np.array(x, dtype=np.float64)
        trans_x = np.matmul(x, self.phi)
        d_hybrid = np.min(np.abs(self.trans_templates - trans_x).sum(axis=1))
        mu_1 = float(np.exp(-np.log(2.0) * (d_hybrid / self.tau_hybrid)))

        d_mmd = float(np.mean(np.abs(x - self.median_vec) / self.std_vec))
        mu_2 = float(np.exp(-np.log(2.0) * (d_mmd / self.tau_mmd)))

        z = (x - self.mean_vec) / (self.tau_cauchy * self.std_vec)
        mu_3 = float(np.mean(1.0 / (1.0 + z ** 2)))

        fused = (mu_1 + mu_2 + mu_3) / 3.0
        return mu_1, mu_2, mu_3, fused, d_hybrid, d_mmd

    def transpile_to_c_header(self, header_path="biometric_weights.h"):
        n_samples, n_feats = self.trans_templates.shape
        lines = [
            "#ifndef BIOMETRIC_WEIGHTS_H",
            "#define BIOMETRIC_WEIGHTS_H",
            "",
            "// Auto-Transpiled Edge Weights for Keystroke Dynamics Authenticator",
            f"#define NUM_TEMPLATES {n_samples}",
            f"#define NUM_FEATURES {n_feats}",
            f"#define TAU_HYBRID {self.tau_hybrid:.8f}f",
            f"#define TAU_MMD {self.tau_mmd:.8f}f",
            f"#define TAU_CAUCHY {self.tau_cauchy:.8f}f",
            f"#define FUSION_PASS_MARK 0.50000000f",
            "",
            "static const float PHI_MATRIX[4][4] = {"
        ]
        for row in self.phi:
            lines.append("    {" + ", ".join(f"{val:.8f}f" for val in row) + "},")
        lines.append("};\n")

        lines.append(f"static const float TRANS_TEMPLATES[{n_samples}][4] = {{")
        for row in self.trans_templates:
            lines.append("    {" + ", ".join(f"{val:.8f}f" for val in row) + "},")
        lines.append("};\n")

        lines.append("static const float MEDIAN_VEC[4] = {" + ", ".join(f"{v:.8f}f" for v in self.median_vec) + "};")
        lines.append("static const float MEAN_VEC[4]   = {" + ", ".join(f"{v:.8f}f" for v in self.mean_vec) + "};")
        lines.append("static const float STD_VEC[4]    = {" + ", ".join(f"{v:.8f}f" for v in self.std_vec) + "};")
        lines.append("\n#endif // BIOMETRIC_WEIGHTS_H\n")

        with open(header_path, "w") as f:
            f.write("\n".join(lines))
        print(f"[TRANSPILER] Exported static C edge weights to {header_path} ({os.path.getsize(header_path)} bytes).")

if __name__ == "__main__":
    engine = FuzzyBiometricTranspiler(RAW_TRAINING_DATA)
    engine.transpile_to_c_header("biometric_weights.h")

    test_cases = {
        "Genuine Login": [101.96, 503.42, 579.43, 577.07],
        "Fatigued Genuine": [112.50, 610.00, 715.00, 710.00],
        "Imposter Attack": [165.00, 920.00, 1120.00, 1115.00]
    }

    print("\n--- SCORE-LEVEL FUZZY FUSION BENCHMARK ---")
    labels, m1_list, m2_list, m3_list, fused_list = [], [], [], [], []
    for name, vec in test_cases.items():
        m1, m2, m3, fused, dh, dm = engine.compute_fuzzy_scores(vec)
        verdict = "GRANTED" if fused >= 0.50 else "DENIED"
        print(f"{name:18s} | M1(Hybrid): {m1:.3f} | M2(MMD): {m2:.3f} | M3(Cauchy): {m3:.3f} ==> Fused: {fused:.3f} [{verdict}]")
        labels.append(name)
        m1_list.append(m1)
        m2_list.append(m2)
        m3_list.append(m3)
        fused_list.append(fused)

    try:
        import matplotlib.pyplot as plt
        x_pos = np.arange(len(labels))
        width = 0.2
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x_pos - 1.5*width, m1_list, width, label="Fuzzy Matrix 1: Hybrid L1")
        ax.bar(x_pos - 0.5*width, m2_list, width, label="Fuzzy Matrix 2: MMD Median")
        ax.bar(x_pos + 0.5*width, m3_list, width, label="Fuzzy Matrix 3: Cauchy")
        ax.bar(x_pos + 1.5*width, fused_list, width, label="Fused Score", edgecolor="black", linewidth=1.5)
        ax.axhline(0.50, color="red", linestyle="--", label="Authentication Threshold (0.50)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Fuzzy Membership Degree [0 - 1]")
        ax.set_title("3-Model Fuzzy Score-Level Fusion Evaluation")
        ax.legend()
        plt.tight_layout()
        plt.savefig("fuzzy_fusion_results.png", dpi=150)
        print("[PLOT] Saved review chart to fuzzy_fusion_results.png")
    except ImportError:
        print("[PLOT] Matplotlib not installed in current env; skipped PNG chart generation.")
