#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include "biometric_weights.h"

void evaluate_attempt(const char* label, const float x[4]) {
    float trans_x[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 1. Matrix Transform: x' = x * PHI
    for (int col = 0; col < NUM_FEATURES; col++) {
        for (int row = 0; row < NUM_FEATURES; row++) {
            trans_x[col] += x[row] * PHI_MATRIX[row][col];
        }
    }

    // 2. Model 1: Hybrid Mahalanobis-Manhattan 1-NN Distance
    float min_l1 = 1e9f;
    for (int i = 0; i < NUM_TEMPLATES; i++) {
        float dist = 0.0f;
        for (int j = 0; j < NUM_FEATURES; j++) {
            dist += fabsf(TRANS_TEMPLATES[i][j] - trans_x[j]);
        }
        if (dist < min_l1) min_l1 = dist;
    }
    float mu_1 = expf(-0.69314718f * (min_l1 / TAU_HYBRID));

    // 3. Model 2: MMD Statistical Distance-to-Median
    float mmd_sum = 0.0f;
    for (int j = 0; j < NUM_FEATURES; j++) {
        mmd_sum += fabsf(x[j] - MEDIAN_VEC[j]) / STD_VEC[j];
    }
    float d_mmd = mmd_sum / (float)NUM_FEATURES;
    float mu_2 = expf(-0.69314718f * (d_mmd / TAU_MMD));

    // 4. Model 3: Cauchy Fuzzy Membership
    float cauchy_sum = 0.0f;
    for (int j = 0; j < NUM_FEATURES; j++) {
        float z = (x[j] - MEAN_VEC[j]) / (TAU_CAUCHY * STD_VEC[j]);
        cauchy_sum += 1.0f / (1.0f + z * z);
    }
    float mu_3 = cauchy_sum / (float)NUM_FEATURES;

    // 5. Score-Level Fusion
    float fused = (mu_1 + mu_2 + mu_3) / 3.0f;
    const char* status = (fused >= FUSION_PASS_MARK) ? "ACCESS GRANTED (GENUINE)" : "ACCESS DENIED (IMPOSTER)";

    printf("\n============================================================\n");
    printf(" ATTEMPT PROFILE : %s\n", label);
    printf(" INPUT VECTOR    : [Dwell: %.2f, UD: %.2f, DD: %.2f, UU: %.2f] ms\n", x[0], x[1], x[2], x[3]);
    printf("------------------------------------------------------------\n");
    printf(" Fuzzy Matrix 1 (Hybrid Mahalanobis-L1) : %.4f (Dist: %.3f)\n", mu_1, min_l1);
    printf(" Fuzzy Matrix 2 (MMD Median Detector)   : %.4f (Dev : %.3f)\n", mu_2, d_mmd);
    printf(" Fuzzy Matrix 3 (Cauchy Membership)     : %.4f\n", mu_3);
    printf("------------------------------------------------------------\n");
    printf(" FUSED CONFIDENCE SCORE : %.4f (Pass Mark: %.2f)\n", fused, FUSION_PASS_MARK);
    printf(" VERDICT                : %s\n", status);
    printf("============================================================\n");
}

void live_console_capture() {
    printf("\n[LIVE EDGE MODE] Type '.tie5Roanl' and press ENTER:\n");
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);

    double down_t[64], up_t[64], active_t[256] = {0};
    int n_keys = 0;

    while (GetAsyncKeyState(VK_RETURN) & 0x8000) Sleep(5);

    while (1) {
        QueryPerformanceCounter(&now);
        double ms = (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;

        if ((GetAsyncKeyState(VK_RETURN) & 0x8000) && n_keys >= 5) break;

        for (int vk = 0x20; vk <= 0xDF; vk++) {
            if (vk == VK_SHIFT || vk == VK_LSHIFT || vk == VK_RSHIFT || vk == VK_CAPITAL) continue;
            int is_down = (GetAsyncKeyState(vk) & 0x8000) != 0;
            if (is_down && active_t[vk] == 0.0) {
                active_t[vk] = ms;
            } else if (!is_down && active_t[vk] > 0.0 && n_keys < 60) {
                down_t[n_keys] = active_t[vk];
                up_t[n_keys] = ms;
                active_t[vk] = 0.0;
                n_keys++;
            }
        }
        Sleep(1);
    }

    if (n_keys < 2) {
        printf("[!] Not enough keystrokes captured.\n");
        return;
    }

    float dwell = 0.0f, ud = 0.0f, dd = 0.0f, uu = 0.0f;
    for (int i = 0; i < n_keys; i++) dwell += (float)(up_t[i] - down_t[i]);
    for (int i = 1; i < n_keys; i++) {
        ud += (float)(down_t[i] - up_t[i-1]);
        dd += (float)(down_t[i] - down_t[i-1]);
        uu += (float)(up_t[i] - up_t[i-1]);
    }
    float vec[4] = {
        dwell / n_keys,
        ud / (n_keys - 1),
        dd / (n_keys - 1),
        uu / (n_keys - 1)
    };
    FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
    evaluate_attempt("Live PowerShell Keystroke Capture", vec);
}

int main(int argc, char* argv[]) {
    if (argc == 2 && strcmp(argv[1], "--live") == 0) {
        live_console_capture();
        return 0;
    }
    if (argc == 5) {
        float custom_vec[4] = {
            (float)atof(argv[1]), (float)atof(argv[2]),
            (float)atof(argv[3]), (float)atof(argv[4])
        };
        evaluate_attempt("Custom CLI Input Vector", custom_vec);
        return 0;
    }

    float genuine_vec[4]  = {101.96f, 503.42f, 579.43f, 577.07f};
    float fatigued_vec[4] = {112.50f, 610.00f, 715.00f, 710.00f};
    float imposter_vec[4] = {165.00f, 920.00f, 1120.00f, 1115.00f};

    printf("=== BIOMETRIC EDGE TRANSPILATION ENGINE (C RUNTIME) ===");
    evaluate_attempt("Test 1: Enrolled Genuine User", genuine_vec);
    evaluate_attempt("Test 2: Genuine User (Slight Fatigue Anomaly)", fatigued_vec);
    evaluate_attempt("Test 3: External Imposter Attack", imposter_vec);
    return 0;
}
