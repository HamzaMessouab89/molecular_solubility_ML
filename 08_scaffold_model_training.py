import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib


# 1. Load Scaffold Split datasets

train_df = pd.read_csv("data/scaffold_train.csv")
test_df = pd.read_csv("data/scaffold_test.csv")


# 2. Define target and features

target = "measured log solubility in mols per litre"
print("\nTraining  LogS:")
print(train_df[target].describe())
print("\nTesting LogS:")
print(test_df[target].describe())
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

X_train = train_df[feature_columns]
y_train = train_df[target]

X_test = test_df[feature_columns]
y_test = test_df[target]


# 4. Display dataset dimensions

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# 5. Build Random Forest model

rf_model = Pipeline([
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1))])


# 6. Train the model

rf_model.fit(X_train, y_train)


# 7. Make predictions

y_pred = rf_model.predict(X_test)


# 8. Evaluate the model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


# 9. Display evaluation results

print("\n===== SCAFFOLD SPLIT MODEL RESULTS =====")

print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))


# 10. Save the trained model
os.makedirs("models",exist_ok=True)
joblib.dump(rf_model,"models/random_forest_scaffold.pkl")

print("\nScaffold model saved successfully!")