import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# Use non-interactive backend so Flask can generate images on the fly
import matplotlib
matplotlib.use('Agg') 

def generate_live_visuals(training_data, save_filename="../visualizations/live_keyprint.png"):
    """Takes the matrix, plots the distribution, and saves it as an image."""
    training_data_np = np.array(training_data, dtype=np.float64)

    feature_names = ["Dwell Time", "Up-Down Flight", "Down-Down Flight", "Up-Up Flight"]
    df_training = pd.DataFrame(training_data_np, columns=feature_names)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle('Live Biometric Key-Print Distribution (Milliseconds)', fontsize=16, fontweight='bold')

    for i, feature in enumerate(feature_names):
        sns.histplot(df_training[feature], kde=True, ax=axes[i], color="teal")
        axes[i].set_title(feature)
        axes[i].set_xlabel('Time (ms)')
        axes[i].set_ylabel('Frequency' if i == 0 else '') 

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    os.makedirs(os.path.dirname(save_filename), exist_ok=True)
    plt.savefig(save_filename)
    plt.close(fig)
    print(f"[VISUALIZER] Graph saved to {save_filename}")