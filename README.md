Molecular-Solubility-ML

Molecular Aqueous Solubility Prediction Using Machine Learning

1. Project Overview

This project focuses on predicting the aqueous solubility (LogS) of chemical compounds using Machine Learning.

Molecular structures are represented using SMILES strings and converted into numerical molecular descriptors with RDKit.

A Random Forest Regressor is used to learn the relationship between molecular properties and measured aqueous solubility.

Two data-splitting strategies are investigated:

- Random Split
- Scaffold Split

The main objective is to evaluate predictive performance and investigate the model's ability to generalize to chemically different molecules.

2. Dataset

The project uses the Delaney (ESOL) dataset, containing 1,128 chemical compounds.

The dataset includes molecular structures and physicochemical properties.

Target variable: Measured LogS (logarithm of aqueous solubility in mol/L).

3. Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- RDKit
- Joblib

4. Molecular Descriptors

RDKit is used to convert SMILES strings into molecular objects and calculate the following descriptors:

- Minimum Degree
- Molecular Weight
- Number of H-Bond Donors
- Number of Rings
- Number of Rotatable Bonds
- Polar Surface Area (TPSA)
- LogP
- Number of H-Bond Acceptors

These descriptors are used as input features for the Machine Learning models.

5. Project Workflow

Step 1: Data Exploration

- Loading and inspecting the dataset.
- Exploring numerical features.
- Analyzing the target variable distribution.
- Identifying missing values and potential outliers.
- Studying correlations between molecular descriptors and LogS.

Step 2: Molecular Descriptor Generation

Using RDKit to calculate molecular descriptors from SMILES representations.

Step 3: Data Preprocessing

Preparing the feature matrix (X) and target variable (y) for Machine Learning.

Step 4: Random Split

The dataset is divided into training and testing sets using an 80/20 random split.

A Random Forest Regressor is trained using the training data.

Step 5: Scaffold Split

A scaffold-based splitting strategy separates molecules according to their core molecular structures.

This approach provides a more challenging evaluation of the model's ability to predict the properties of structurally different molecules.

Step 6: Model Evaluation

Model performance is evaluated using:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)

Step 7: Hyperparameter Optimization

RandomizedSearchCV is included in the Random Split training workflow to explore different Random Forest hyperparameter configurations through cross-validation.

Step 8: Molecular Solubility Prediction

The prediction pipeline accepts a new molecule in SMILES format.

RDKit calculates its molecular descriptors, and the trained model predicts its LogS value.

The logarithmic prediction can be converted into molar solubility using:

[
S = 10^{LogS}
]

Step 9: Model Comparison and Visualization

The evaluation results of Random Split and Scaffold Split are collected and presented in comparison tables and visualizations.

6. Model Performance

The recorded evaluation results are:

Metric| Random Split| Scaffold Split
MAE| 0.512| 0.467
RMSE| 0.749| 0.660
R²| 0.881| 0.887

Results interpretation:

- Both models achieved good predictive performance on their respective test sets.
- Scaffold Split obtained slightly better recorded metrics.
- The two models were evaluated on different test sets. Therefore, these results do not establish that one splitting strategy is inherently superior.

7. Project Structure

Molecular-Solubility-ML/
│
├── data/
│   ├── delaney-processed.csv
│   ├── combind_dataset.csv
│   ├── scaffold_train.csv
│   ├── scaffold_test.csv
│   ├── test_predictions.csv
│   └── scaffold_predictions.csv
│
├── src/
│   └── molecule_test.py
│
├── models/
│
├── results/
│   ├── model_comparison.csv
│   └── model_comparison.png
│
├── 01_data_exploration.py
├── 02_generate_descriptors.py
├── 03_preprocessing.py
├── 04_model_training.py
├── 05_predict.py
├── 06_evaluate_model.py
├── 07_scaffold_split.py
├── 08_scaffold_model_training.py
├── 09_predict_scaffold.py
├── 10_evaluate_scaffolds.py
├── 11_compare_model.py
├── 12_visualize_comparison.py
│
├── test_environment.py
├── requirements.txt
├── README.md
└── .gitignore

8. Installation and Usage

Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL
cd Molecular-Solubility-ML

Create a virtual environment

python -m venv .venv

Activate the environment on Linux

source .venv/bin/activate

Install dependencies

pip install -r requirements.txt

Run the project

Run the scripts in the appropriate order:

1. Data exploration.
2. Molecular descriptor generation.
3. Data preprocessing.
4. Random Forest training.
5. Scaffold splitting and model training.
6. Model evaluation.
7. Model comparison and visualization.
8. Molecular solubility prediction.

9. Limitations

- Model predictions depend on the chemical space represented in the training dataset.
- Predictions for structurally unfamiliar molecules may be less reliable.
- Different data-splitting strategies can produce different evaluation results.
- Further validation is needed to assess generalization to new chemical compounds.

10. Future Improvements

- More extensive hyperparameter optimization.
- Additional molecular descriptors.
- Comparison with other Machine Learning algorithms.
- Improved chemical-domain generalization.
- Integration of additional molecular datasets.

11. Author and Project Information

Project: Molecular-Solubility-ML

Field: Machine Learning / Cheminformatics / Computational Chemistry

Objective: Applying Machine Learning to molecular property prediction.