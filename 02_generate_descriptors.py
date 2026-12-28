import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors
# Load the dataset
df = pd.read_csv("data/delaney-processed.csv")
# Display the first few rows of the dataset
print(df["smiles"].head())
# Dataset Dimensions
print("\nDataset Dimensions:", df.shape)
#function to calculate molecular descriptors
def calculate_descriptors(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return {"Molecular Weight": Descriptors.MolWt(molecule),
            "logP": Descriptors.MolLogP(molecule),
            "TPSA": Descriptors.TPSA(molecule),
            "Number of Rotatable Bonds": Descriptors.NumRotatableBonds(molecule),
            "Number of H-Bond Donors": Descriptors.NumHDonors(molecule),
            "Number of H-Bond Acceptors": Descriptors.NumHAcceptors(molecule),
            "Rings": Descriptors.RingCount(molecule)}
results = calculate_descriptors("CCO")
print(f"Descriptors for CCO: {results}")
#calculate descriptors for all molecules in the dataset
discriptors_list = []
for smiles in df["smiles"]:
    descriptors = calculate_descriptors(smiles)
    discriptors_list.append(descriptors)
#covert the list to DataFrame
discriptors_df=pd.DataFrame(discriptors_list)
print(f"Descriptors DataFrame:{discriptors_df.head()}")
print(f"Descriptors DataFrame shape: {discriptors_df.shape}")
#combine original dataset with descriptors DataFrame
combined_df = pd.concat([df, discriptors_df], axis=1)
print(f"Combined DataFrame shape: {combined_df.shape}")
#Inspect final dataset
print(f"Final columns: {combined_df.columns.tolist()}")
print(f"Final dataset head:\n{combined_df.head()}")
print(f"\nMissing values in final dataset:{combined_df.isnull().sum()}")
#statistics analysis of solubility 
target="measured log solubility in mols per litre"
print(f"\nSolubility statistics:\n{combined_df[target].describe()}")
#plot histogram of solubility
plt.figure(figsize=(8, 5))
plt.hist(combined_df[target], bins=30)
plt.title('Distribution of Measured Log Solubility')
plt.xlabel('Measured Log Solubility (mols per litre)')
plt.ylabel('Number of Molecules')
plt.savefig('solubility_distribution.png', dpi=300)
plt.close()
print("Histogram of solubility distribution saved as 'solubility_distribution.png'")
#Distribution shape analysis
skewness = combined_df[target].skew()
kurtosis = combined_df[target].kurtosis()
print(f"\nSkewness of solubility distribution: {skewness}")
print(f"Kurtosis of solubility distribution: {kurtosis}")
#outlier Analysis
plt.figure(figsize=(8, 5))
sns.boxplot(x=combined_df[target])
plt.title('Boxplot of Measured Log Solubility')
plt.xlabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_boxplot.png', dpi=300)
plt.close()
print("Boxplot of solubility distribution saved as 'solubility_boxplot.png'")
Q1 = combined_df[target].quantile(0.25)
Q3 = combined_df[target].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = combined_df[(combined_df[target] < lower_bound) | (combined_df[target] > upper_bound)]
print(f"\nNumber of outliers in solubility distribution: {len(outliers)}")
print(outliers[["Compound ID", target]])
print(f"Lower bound for outliers: {lower_bound}, Upper bound for outliers: {upper_bound}")
#Data Inspection and Debugging
#1.Inspect the target variable and its shape
print("Target variable for solubility prediction:", target)
print("Target shape:", combined_df[target].shape)
#2.Detect dupllicate column names
print("Duplicates columns in the dataset:", combined_df.columns[combined_df.columns.duplicated()])
#3.inspect duplicate molecular weight columns
print("Molecular weight shape:", combined_df["Molecular Weight"].shape)
#Select all columns named "Molecular Weight" 
molecular_weight = combined_df.loc[:,combined_df.columns=="Molecular Weight"]
print(f"Molecular weight.head():\n{molecular_weight.head()}")
#check whether the duplicate columns are identical
print(f"Are both columns identical? {molecular_weight.iloc[:,0].equals(molecular_weight.iloc[:,1])}")#true
#Remove duplicate columns
combined_df = combined_df.loc[:,~combined_df.columns.duplicated()]
print("Dataset shape after removing duplicates:", combined_df["Molecular Weight"].shape)

#scatter plot of solubility vs molecular weight
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="Molecular Weight", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs Molecular Weight')
plt.xlabel('Molecular Weight')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_molecular_weight.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs molecular weight saved as 'solubility_vs_molecular_weight.png'")
#correlation analysi
correlation_matrix = combined_df["Molecular Weight"].corr(combined_df[target])
print(f"\nCorrelation between Molecular Weight and Measured Log Solubility: {correlation_matrix}")#Molecular weight vs log solubility correlation is -0.64018.. Interpretation:A moderate-to-strong negative linear relationship was observed.
#scatterplot of LogP
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="logP", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs logP')
plt.xlabel('logP')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_logP.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs logP saved as 'solubility_vs_logP.png'")
#correlation analysi
correlation_matrix = combined_df["logP"].corr(combined_df[target])
print(f"\nCorrelation between logP and Measured Log Solubility: {correlation_matrix}")
print(combined_df["logP"].describe())
#scatterplot of TPSA 
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="TPSA", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs TPSA')
plt.xlabel('TPSA')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_TPSA.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs molecular weight saved as 'solubility_vs_molecular_weight.png'")
#correlation analysi
correlation_matrix = combined_df["TPSA"].corr(combined_df[target])
print(f"\nCorrelation between TPSA and Measured Log Solubility: {correlation_matrix}")
#scetterplot 
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="Number of H-Bond Donors", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs Number of H-Bond Donors')
plt.xlabel('Number of H-Bond Donors')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_Number of H-Bond Donors.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs Number of H-Bond Donors saved as 'solubility_vs_molecular_weight.png'")
#correlation analysi
correlation_matrix = combined_df["Number of H-Bond Donors"].corr(combined_df[target])
print(f"\nCorrelation between Number of H-Bond Donors and Measured Log Solubility: {correlation_matrix}")
print(combined_df.columns.tolist())
#Number of H-Bond Acceptors
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="Number of H-Bond Acceptors", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs Number of H-Bond Acceptors')
plt.xlabel('Number of H-Bond Acceptors')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_Number of H-Bond Acceptors.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs Number of H-Bond Acceptors saved as 'solubility_vs_molecular_weight.png'")
#correlation analysi
correlation_matrix = combined_df["Number of H-Bond Acceptors"].corr(combined_df[target])
print(f"\nCorrelation between Number of H-Bond Acceptors and Measured Log Solubility: {correlation_matrix}")
print(combined_df.columns.tolist())

#Number of Rings
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="Number of Rings", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs Number of H-Bond Acceptors')
plt.xlabel('Number of Rings')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_Number of Rings.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs Number of Rings saved as 'solubility_vs_molecular_weight.png'")
#correlation analysi
correlation_matrix = combined_df["Number of Rings"].corr(combined_df[target])
print(f"\nCorrelation between Number of Rings and Measured Log Solubility: {correlation_matrix}")
#Number of Rotatable Bonds
plt.figure(figsize=(8, 5))
sns.scatterplot(data=combined_df, x="Number of Rotatable Bonds", y=target, alpha=0.5)
plt.title('Measured Log Solubility vs Number of Rotatable Bonds')
plt.xlabel('Number of Rotatable Bonds')
plt.ylabel('Measured Log Solubility (mols per litre)')
plt.savefig('solubility_vs_Number of Rotatable Bonds.png', dpi=300)
plt.close()
print("Scatter plot of solubility vs Number of Rotatable Bonds saved as 'solubility_vs_molecular_weight.png'")
#correlation analysi
correlation_matrix = combined_df["Number of Rotatable Bonds"].corr(combined_df[target])
print(f"\nCorrelation between Number of Rotatable Bonds and Measured Log Solubility: {correlation_matrix}")
#full-correlation Matrix
full_correlation_matrix = combined_df.select_dtypes(include="number").corr()
print("shape:",full_correlation_matrix.shape)
print(full_correlation_matrix.to_string())
print(combined_df.columns.tolist())
#heatmp
cols={"measured log solubility in mols per litre":"logS",
      "logP":"logP",
      'Molecular Weight':"MW",
    "Number of H-Bond Donors":"HBD",
    "Number of Rotatable Bonds":"RotB",
    "TPSA":"TPSA",
    "Number of H-Bond Acceptors":"HBAccep"
    }
df_plot=combined_df[list(cols.keys())].rename(columns=cols)
full_correlation_matrix =df_plot.corr()
plt.figure(figsize=(8,6))
sns.heatmap(full_correlation_matrix,annot=True,fmt="2f",cmap="coolwarm",center=0,vmin=-1,vmax=1,square=True)
plt.tight_layout()
plt.savefig("correlation_heatmp.png",dpi=300,bbox_inches="tight")
plt.close()
#Data Quality check
# print(f"\nMissing Values:{combined_df.isnull().sum().to_string()}")
# print(f"\nDuplicated Rows:{combined_df.duplicated().sum()}")
# print(f"\nDataset Shape:{combined_df.shape}")
missinge =combined_df.isnull().sum()
print(missinge[missinge>0])
#save 
combined_df.to_csv("data/combind_dataset.csv",index=False)