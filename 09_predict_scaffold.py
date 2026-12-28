import pandas as pd
import joblib

from rdkit import Chem
from rdkit.Chem import Descriptors


# 1. Load Scaffold Random Forest model

model = joblib.load(
    "models/random_forest_scaffold.pkl"
)


# 2. Features used during Scaffold training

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


# 3. Calculate molecular descriptors

def calculate_descriptors(smiles):

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        return None

    descriptors = {

        "Minimum Degree": min(
            atom.GetDegree()
            for atom in molecule.GetAtoms()
        ),

        "Molecular Weight":
            Descriptors.MolWt(molecule),

        "Number of H-Bond Donors":
            Descriptors.NumHDonors(molecule),

        "Number of Rings":
            Descriptors.RingCount(molecule),

        "Number of Rotatable Bonds":
            Descriptors.NumRotatableBonds(molecule),

        "Polar Surface Area":
            Descriptors.TPSA(molecule),

        "logP":
            Descriptors.MolLogP(molecule),

        "Number of H-Bond Acceptors":
            Descriptors.NumHAcceptors(molecule)
    }

    return descriptors


# 4. Get a new molecule from the user

smiles = input("Enter molecular SMILES: ")


# 5. Calculate descriptors

descriptors = calculate_descriptors(smiles)


if descriptors is None:

    print("Invalid SMILES!")

else:

    # 6. Convert descriptors into DataFrame

    X_new = pd.DataFrame(
        [descriptors],
        columns=feature_columns
    )

    # 7. Predict LogS

    predicted_logS = model.predict(X_new)[0]

    # 8. Convert LogS to mol/L

    predicted_solubility = 10 ** predicted_logS

    # 9. Display results

    print("\n===== SCAFFOLD MODEL PREDICTION =====")

    print("Predicted LogS:", round(predicted_logS, 4))

    print(
        "Predicted Solubility:",
        f"{predicted_solubility:.6g}",
        "mol/L"
    )