import pandas as pd
import numpy as np
import joblib

import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load test dataset

test_df = pd.read_csv("data/scaffold_test.csv")

# 2. Define target and features

target = "measured log solubility in mols per litre"

feature_columns = [
    "Minimum Degree",
    "Molecular Weight",
    "Number of H-Bond Donors",
    "Number of Rings",
    "Number of Rotatable Bonds",
    "Polar Surface Area",
    "logP",
    "Number of H-Bond Acceptors"
]

# 3. Separate features and target

X_test = test_df[feature_columns]
y_test = test_df[target]

# 4. Load trained Scaffold model

model = joblib.load(
    "models/random_forest_scaffold.pkl"
)

# 5. Make predictions

y_pred = model.predict(X_test)

# 6. Calculate evaluation metrics

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# 7. Display results

print("\n===== SCAFFOLD MODEL EVALUATION =====")

print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))

# 8. Compare actual and predicted values

plt.figure(figsize=(7, 6))

plt.scatter(y_test, y_pred, alpha=0.7)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual LogS")
plt.ylabel("Predicted LogS")

plt.title("Scaffold Split: Actual vs Predicted")

plt.tight_layout()

plt.savefig("scaffold_evaluation.png")

plt.show()

# 9. Save predictions

results = pd.DataFrame({
    "Actual LogS": y_test.values,
    "Predicted LogS": y_pred
})

results.to_csv(
    "data/scaffold_predictions.csv",
    index=False
)

print("\nEvaluation completed successfully!")