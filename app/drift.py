# drift.py
import pandas as pd
from scipy.stats import ks_2samp
from sample_data import generate_data

# Load training data (replace with real training set)
train_df = pd.read_csv("train.csv")  # Columns: age, chol, trestbps, thalach

# Generate random data (same as used in prediction)
generated_df = generate_data(100)

# Compute per-feature drift using Kolmogorov-Smirnov test
drift_results = {}
for col in train_df.columns:
    stat, p_value = ks_2samp(train_df[col], generated_df[col])
    drift_results[col] = {"ks_stat": stat, "p_value": p_value, "drifted": p_value < 0.05}

print("Input Drift Results:")
print(drift_results)
