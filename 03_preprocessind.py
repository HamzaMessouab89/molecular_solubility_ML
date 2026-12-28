from sklearn.model_selection import train_test_split
import pandas as pd
#Load the combined dataset
df=pd.read_csv("data/combind_dataset.csv")
#Inspect the dataset
print("Dataset shape:",df.shape)
print(f"\nFirst 5rows:{df.head()} \nColumn names:{df.columns.tolist()}")
#Defind Features and Target
target ="measured log solubility in mols per litre"
#Define Features
feature_columns =['Minimum Degree',
                  'Molecular Weight',
                  'Number of H-Bond Donors',
                  "Number of Rings",
                  'Number of Rotatable Bonds',
                  'Polar Surface Area',
                    'logP',
                    'Number of H-Bond Acceptors']
X =df[feature_columns]
y=df[target]
print(f"X shape:",X.shape)
print(f"y shape:",y.shape)
#Split the dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
#check the dimension
print("X_train",X_train.shape)
print("X_test",X_test.shape)
print("y_train",y_train.shape)
print("y_test",y_test.shape)

