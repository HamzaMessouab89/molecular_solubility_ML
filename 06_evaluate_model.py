import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score)

# Load dataset
df = pd.read_csv("data/combind_dataset.csv")

# Define target and features
target = "measured log solubility in mols per litre"

feature_columns = [
    "Minimum Degree",
    "Molecular Weight",
    "Number of H-Bond Donors",
    "Number of Rings",
    "Number of Rotatable Bonds",
    "Polar Surface Area",
    "logP",
    "Number of H-Bond Acceptors"]

X = df[feature_columns]
y = df[target]

# Recreate the same test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Load trained model
model = joblib.load("src/solubility_model.pkl")

# Predict test data
y_pred = model.predict(X_test)

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual LogS": y_test.values,
    "Predicted LogS": y_pred,
    "Absolute Error": np.abs(y_test.values - y_pred)})

print("\nFirst 10 Predictions:")
print(results.head(10))

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

# Save results
results.to_csv("data/test_predictions.csv", index=False)

print("\nResults saved successfully!")