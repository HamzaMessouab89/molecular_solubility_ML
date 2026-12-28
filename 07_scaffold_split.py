import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import GroupShuffleSplit


# 1. Load dataset
df = pd.read_csv("data/combind_dataset.csv")


# 2. Generate scaffold for each molecule
def get_group(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

    # If molecule has no ring/scaffold,
    # use its canonical SMILES as its group
    if scaffold == "":
        return Chem.MolToSmiles(mol, canonical=True)

    return scaffold


# 3. Apply function to all molecules
df["Group"] = df["smiles"].apply(get_group)


# 4. Define target and features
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


# 5. Check missing values
print("Missing groups:", df["Group"].isna().sum())

print("\nMissing values in features:")
print(df[feature_columns].isna().sum())

print("\nMissing values in target:")
print(df[target].isna().sum())


# 6. Remove rows with missing required values
df = df.dropna(
    subset=feature_columns + [target, "Group"]
).copy()

print("\nDataset shape after cleaning:", df.shape)


# 7. Define X, y and groups
X = df[feature_columns]
y = df[target]
groups = df["Group"]


# 8. Scaffold-based split
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(X, y, groups=groups)
)


# 9. Create training and test datasets
train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()


# 10. Verify scaffold separation
train_groups = set(train_df["Group"])
test_groups = set(test_df["Group"])

common_scaffolds = train_groups.intersection(test_groups)


# 11. Display results
print("\n===== SCAFFOLD SPLIT RESULTS =====")

print("Total molecules:", len(df))
print("Training molecules:", len(train_df))
print("Test molecules:", len(test_df))

print("Training scaffolds:", len(train_groups))
print("Test scaffolds:", len(test_groups))

print("Common scaffolds:", len(common_scaffolds))


# 12. Save datasets
train_df.to_csv("data/scaffold_train.csv", index=False)
test_df.to_csv("data/scaffold_test.csv", index=False)

print("\nDatasets saved successfully!")