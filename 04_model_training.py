from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import pandas as pd
#Load the combined dataset
df=pd.read_csv("data/combind_dataset.csv")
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
#Split the dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
#Build Pipeline
model=Pipeline([("scaler",StandardScaler()),("regressor",LinearRegression())])
#train model
model.fit(X_train,y_train)

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np
#Make predictions
y_pred=model.predict(X_test)
#Evaluate model
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pred)
#Display result
print("\nModel Evaluation:")
print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("R2 Score",r2)
#Model RandomForstRegressor
from sklearn.ensemble import RandomForestRegressor
#Random Forst Pipeline
rf_model=Pipeline([("regressor",RandomForestRegressor(n_estimators=200,
                                                      random_state=42,
                                                      n_jobs=-1))])
#Train Random Forest
rf_model=rf_model.fit(X_train,y_train)
#Make prediction
rf_pred=rf_model.predict(X_test)
#evaluate random forest
rf_mae=mean_absolute_error(y_test,rf_pred)
rf_mse=mean_squared_error(y_test,rf_pred)
rf_rmse=np.sqrt(rf_mse)
rf_r2=r2_score(y_test,rf_pred)
print("\nRandom Forst Evaluation:")
print("MAE:",rf_mae)
print("MSE:",rf_mse)
print("RMSE:",rf_rmse)
print("R2 Score:",rf_r2)
#Fold Cross Validation
from sklearn.model_selection import cross_val_score
cv_scores=cross_val_score(rf_model,X_train,y_train,cv=5,scoring="r2",n_jobs=-1)
print("\nCross Validation R2 Scores:")
print(cv_scores)
print("Mean CV R2:",cv_scores.mean())
print("Standard Deviation",cv_scores.std())
#Hyperparameters Tuning
from sklearn.model_selection import RandomizedSearchCV
param_grid={"regressor__n_estimators":[100,200,300,500],
            "regressor__max_depth":[None,10,20,30],
            "regressor__min_samples_split":[2,5,10],
            "regressor__min_samples_leaf":[1,2,4],
            "regressor__max_features":["sqrt",1.0]}
random_search =RandomizedSearchCV(estimator=rf_model,param_distributions=param_grid,n_iter=30,cv=5,scoring="r2",random_state=42,n_jobs=-1)
random_search.fit(X_train,y_train)
print("\nBest parameters:")
print(random_search.best_params_)
print("\nBest CV R2:")
print(random_search.best_score_)
best_model=random_search.best_estimator_
best_pred=best_model.predict(X_test)
print("\nTuned Model Test R2:",r2_score(y_test,best_pred))
print("Tuned Model Test MAE:",mean_absolute_error(y_test,best_pred))
#Feature Importance
importances=best_model.named_steps["regressor"].feature_importances_
importance_df=pd.DataFrame({"Feature":feature_columns,
                            "Importance":importances})
importance_df=importance_df.sort_values(by="Importance",ascending=False)
print("\nFeature Importance:",importance_df)

#save the best model
import joblib
joblib.dump(best_model,"src/solubility_model.pkl")
print("\nModel saved successfully!")
