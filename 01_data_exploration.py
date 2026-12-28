import pandas as pd
# Load the dataset
df =pd.read_csv("data/delaney-processed.csv")
# Display the first few rows of the dataset
print(df.head())
#Dataset Dimensions
print("\nDataset Dimensions:", df.shape)
#Data Types
print("\nData Types:")
print(df.dtypes)
#Data information
print("\nData Information:")
print(df.info())
#Missing Values
print("\nMissing Values:")
print(df.isnull().sum())
#name of the columns
print("\nColumn Names:")
print(df.columns)
print("\nDataset Columns:")
for column in df.columns:
    print(column)
#Define Features and Target Variable
feature_columns = ["Minimum Degree",
                    "Molecular Weight",
                    "Number of H-Bond Donors",
                    "Number of Rings",
                    "Number of Rotatable Bonds",
                    "Polar Surface Area"]
X =df[feature_columns]
y =df["measured log solubility in mols per litre"]
print(f"X shape: {X.shape}, y shape: {y.shape}")
print(f"\nFeatures:\n{X.head()} \nTarget Variable:\n{y.head()}")
