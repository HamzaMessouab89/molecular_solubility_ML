from rdkit import Chem
from rdkit.Chem import Descriptors
#SMILES representation of a molecule
smiles = "CCO"  # Ethanol
#Convert SMILES to RDKit molecule object
molecule = Chem.MolFromSmiles(smiles)
#Calculate molecular descriptors
molecular_weight = Descriptors.MolWt(molecule)
print(f"Molecular weight of {smiles}: {molecular_weight}")
#logP value calculation
logP = Descriptors.MolLogP(molecule)
print(f"logP value of {smiles}: {logP}")
#Topological Polar Surface Area (TPSA) calculation
tpsa = Descriptors.TPSA(molecule)
print(f"Topological Polar Surface Area (TPSA) of {smiles}: {tpsa}")
#Number of rotatable bonds calculation
num_rotatable_bonds = Descriptors.NumRotatableBonds(molecule)
print(f"Number of rotatable bonds in {smiles}: {num_rotatable_bonds}")
#Number of hydrogen bond donors calculation
num_hbond_donors = Descriptors.NumHDonors(molecule)
print(f"Number of hydrogen bond donors in {smiles}: {num_hbond_donors}")
#Number of hydrogen bond acceptors calculation
num_hbond_acceptors = Descriptors.NumHAcceptors(molecule)
print(f"Number of hydrogen bond acceptors in {smiles}: {num_hbond_acceptors}")
#Example 2
molecules ={"Ethanol": "CCO", "Acetone": "CC(=O)C", "Benzene": "c1ccccc1"}
for name,smiles in molecules.items():
    molecule = Chem.MolFromSmiles(smiles)
    molecular_weight = Descriptors.MolWt(molecule)
    logP = Descriptors.MolLogP(molecule)
    tpsa = Descriptors.TPSA(molecule)
    num_rotatable_bonds = Descriptors.NumRotatableBonds(molecule)
    num_hbond_donors = Descriptors.NumHDonors(molecule)
    num_hbond_acceptors = Descriptors.NumHAcceptors(molecule)
    print(f"\n{name} ({smiles}):")
    print(f"Molecular weight: {molecular_weight}")
    print(f"logP value: {logP}")
    print(f"Topological Polar Surface Area (TPSA): {tpsa}")
    print(f"Number of rotatable bonds: {num_rotatable_bonds}")
    print(f"Number of hydrogen bond donors: {num_hbond_donors}")
    print(f"Number of hydrogen bond acceptors: {num_hbond_acceptors}")


