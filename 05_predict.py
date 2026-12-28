import pandas as pd
import joblib

from rdkit import Chem
from rdkit.Chem import Descriptors


# Load the trained model
model = joblib.load("src/solubility_model.pkl")


# Features used during training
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


# Function to calculate molecular descriptors
def calculate_descriptors(smiles):

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        return None

    descriptors = {
        "Minimum Degree": min(
            atom.GetDegree() for atom in molecule.GetAtoms()
        ),

        "Molecular Weight": Descriptors.MolWt(molecule),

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


# Get a new molecule from the user
smiles = input("Enter molecular SMILES: ")

# Calculate descriptors
descriptors = calculate_descriptors(smiles)

if descriptors is None:

    print("Invalid SMILES!")

else:

    # Convert descriptors into a DataFrame
    X_new = pd.DataFrame(
        [descriptors],
        columns=feature_columns
    )

    # Predict LogS
    predicted_logS = model.predict(X_new)[0]

    # Convert LogS to mol/L
    predicted_solubility = 10 ** predicted_logS

    print("\nPredicted LogS:", predicted_logS)

    print(
        "Predicted Solubility:",
        predicted_solubility,
        "mol/L"
    )