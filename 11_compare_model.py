import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import os

# Load predictions
random_df = pd.read_csv("data/test_predictions.csv")
scaffold_df = pd.read_csv("data/scaffold_predictions.csv")


# Function to calculate evaluation metrics
def calculate_metrics(df):

    y_true = df["Actual LogS"]
    y_pred = df["Predicted LogS"]

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return mae, rmse, r2


# Calculate metrics for both models
random_metrics = calculate_metrics(random_df)
scaffold_metrics = calculate_metrics(scaffold_df)


# Create comparison table
comparison = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Random Split": random_metrics,
    "Scaffold Split": scaffold_metrics
})

print("\n===== MODEL COMPARISON =====")
print(comparison.round(4))


# Save comparison
os.makedirs("results", exist_ok=True)
comparison.to_csv("results/model_comparison.csv", index=False)

print("\nComparison saved successfully!")