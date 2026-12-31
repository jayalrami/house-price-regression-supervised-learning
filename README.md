# House Price Regression – Supervised Learning

## 📌 Project Overview

This project implements an end-to-end **Supervised Machine Learning Regression** pipeline to predict house sale prices using the **Ames Housing / House Prices: Advanced Regression Techniques** dataset.

The target variable is `SalePrice`, which represents the final sale price of a house in USD.

The project covers the complete machine learning workflow:

- Data loading and exploration
- Missing value analysis and handling
- Outlier detection and removal
- Exploratory Data Analysis (EDA)
- Feature engineering
- Categorical encoding
- Numerical feature scaling
- Log transformation
- Train-test split
- Multiple regression models
- Cross-validation
- Hyperparameter tuning
- Model comparison
- Residual analysis
- Feature importance analysis
- Model saving and loading

---

## 📂 Dataset

The dataset used in this project is:

**House Prices: Advanced Regression Techniques**

Source:

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

The project uses only:

```text
train.csv
```

The dataset contains:

- 1460 original rows
- 79 input features
- 1 target variable: `SalePrice`

After preprocessing and outlier removal, the final dataset contains approximately **1458 rows**.

---

## 🎯 Objective

The main objective is to build a regression model that can accurately predict house sale prices based on property characteristics such as:

- Overall quality
- Living area
- Basement area
- Garage size
- Number of rooms
- Year built
- Neighborhood
- Kitchen quality
- Exterior quality
- And other house-related features

---

## 🔄 Machine Learning Workflow

```text
Raw Dataset
     ↓
Data Loading
     ↓
Data Exploration
     ↓
Missing Value Analysis
     ↓
Missing Value Handling
     ↓
Outlier Removal
     ↓
Feature Engineering
     ↓
Train-Test Split
     ↓
Encoding & Scaling
     ↓
Log Transformation
     ↓
Model Training
     ↓
Model Evaluation
     ↓
Cross Validation
     ↓
Hyperparameter Tuning
     ↓
Best Model Selection
     ↓
Residual Analysis
     ↓
Feature Importance
     ↓
Save Final Model
```

---

## 🧹 Data Preprocessing

### Missing Values

Columns with more than 80% missing values were removed:

```text
PoolQC
MiscFeature
Alley
Fence
```

Some categorical missing values represent the absence of a feature, so they were replaced with:

```text
None
```

Examples:

```text
GarageType
GarageFinish
GarageQual
GarageCond
BsmtQual
BsmtCond
BsmtExposure
BsmtFinType1
BsmtFinType2
FireplaceQu
MasVnrType
```

Numerical missing values representing absence were replaced with:

```text
0
```

Other numerical missing values were handled using the median.

Remaining categorical missing values were handled using the most frequent value.

---

## 🚨 Outlier Handling

Two extreme observations were removed based on unusually large `GrLivArea` combined with relatively low `SalePrice`.

The filtering condition was:

```python
df = df[
    ~(
        (df["GrLivArea"] > 4000) &
        (df["SalePrice"] < 300000)
    )
]
```

This helps reduce the influence of extreme observations on regression models.

---

## 🛠️ Feature Engineering

The following features were created:

### TotalSF

Total usable floor area:

```python
df["TotalSF"] = (
    df["TotalBsmtSF"] +
    df["1stFlrSF"] +
    df["2ndFlrSF"]
)
```

### HouseAge

Age of the house when it was sold:

```python
df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
```

### RemodAge

Years since the house was remodeled:

```python
df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
```

### HasGarage

Indicates whether the house has a garage:

```python
df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
```

### HasPool

Indicates whether the house has a swimming pool:

```python
df["HasPool"] = (df["PoolArea"] > 0).astype(int)
```

---

## 🔢 Encoding

Ordinal encoding was used for quality-related features:

```text
None → 0
Po   → 1
Fa   → 2
TA   → 3
Gd   → 4
Ex   → 5
```

Applied to:

```text
ExterQual
KitchenQual
BsmtQual
FireplaceQu
```

One-hot encoding was used for nominal categorical variables with relatively low cardinality.

`Neighborhood`, which has higher cardinality, was handled using ordinal encoding.

---

## 📊 Numerical Feature Processing

Numerical features were analyzed using skewness.

Features with:

```text
|skewness| > 0.75
```

were log-transformed using:

```python
np.log1p()
```

Numerical features were then standardized using:

```python
StandardScaler
```

---

## 📈 Target Transformation

Because house prices are highly right-skewed, the target variable was transformed using:

```python
y = np.log1p(df["SalePrice"])
```

After prediction,
np.expm1()

✂️ Train-Test Split

The dataset was divided into:

80% → Training data
20% → Testing data

using:

train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

🤖 Models Used

The following regression models were trained and compared:

1. Linear Regression

A baseline linear regression model used to establish a simple benchmark.

2. Ridge Regression

Ridge Regression uses L2 regularization to reduce the effect of large coefficients and help control multicollinearity.

3. Lasso Regression

Lasso Regression uses L1 regularization and can automatically reduce some coefficients to zero, providing feature selection.

4. Random Forest Regressor

Random Forest is an ensemble of decision trees that can capture nonlinear relationships between house features and price.

5. XGBoost Regressor

XGBoost is a gradient boosting algorithm that builds trees sequentially and is effective for structured/tabular data.

📏 Evaluation Metrics

The models were evaluated using:

RMSE

Root Mean Squared Error:

RMSE = √Mean Squared Error

Lower RMSE is better.

MAE

Mean Absolute Error:

MAE = Mean Absolute Error

Lower MAE is better.

R² Score

R² measures how much variation in house prices is explained by the model.

Higher R² is better.

🔁 Cross Validation

5-fold cross-validation was used to evaluate model stability.

The training data was divided into five parts.

Fold 1 → Validation
Fold 2 → Validation
Fold 3 → Validation
Fold 4 → Validation
Fold 5 → Validation

The average CV RMSE was used as an additional performance indicator.

⚙️ Hyperparameter Tuning

XGBoost hyperparameters were tuned using RandomizedSearchCV.

Parameters included:

n_estimators
learning_rate
max_depth
subsample
colsample_bytree

Example search ranges:

param_distributions = {
    "model__n_estimators": [200, 300, 500, 700],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_depth": [3, 4, 5, 6],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0]
}

🏆 Model Selection

The final model was selected based primarily on:

Lowest RMSE

Lowest MAE

Highest R²

Cross-validation performance

Model stability

The actual model performance can be found in:

outputs/model_comparison.csv

📊 Output Files

The project contains an outputs folder:

outputs/
│
├── model_comparison.csv
├── predictions.csv
├── feature_importance.csv
├── residuals.csv
│
├── actual_vs_predicted.png
├── residuals_vs_fitted.png
├── residual_histogram.png
└── residual_qq_plot.png

model_comparison.csv

Contains the performance comparison of all trained models.

predictions.csv

Contains:

Actual SalePrice
Predicted SalePrice

feature_importance.csv

Contains feature importance values from the selected tree-based model.

residuals.csv

Contains actual price, predicted price and residual values.

📉 Residual Analysis

Residual analysis was performed using:

Residuals vs Fitted Values

Residual Histogram

Q-Q Plot

These plots help determine whether prediction errors show systematic patterns.

Ideally:

Residuals should be distributed around zero.

There should not be a strong visible pattern.

Residual variance should remain reasonably stable.

Q-Q plot points should approximately follow the diagonal line.

💾 Saved Model

The final trained pipeline is saved as:

house_price_model.pkl

The saved pipeline includes:

Preprocessing
      +
Encoding
      +
Scaling
      +
Final Regression Model

It can be loaded using:

import joblib

model = joblib.load("house_price_model.pkl")

Prediction:

prediction_log = model.predict(X_new)

prediction = np.expm1(prediction_log)

📁 Project Structure

house-price-regression-supervised-learning/
│
├── HousePrice_SupervisedLearning.ipynb
│
├── house_price_model.pkl
│
├── summary_report.md
│
├── requirements.txt
│
├── README.md
│
└── outputs/
    ├── model_comparison.csv
    ├── predictions.csv
    ├── feature_importance.csv
    ├── residuals.csv
    ├── actual_vs_predicted.png
    ├── residuals_vs_fitted.png
    ├── residual_histogram.png
    └── residual_qq_plot.png

🚀 How to Run the Project

1. Clone the repository

git clone https://github.com/YOUR_USERNAME/house-price-regression-supervised-learning.git

2. Open the project

cd house-price-regression-supervised-learning

3. Install dependencies

pip install -r requirements.txt

4. Open Jupyter Notebook

jupyter notebook

Open:

HousePrice_SupervisedLearning.ipynb

Run all cells from beginning to end.

📦 Requirements

Main libraries used:

numpy
pandas
matplotlib
scikit-learn
scipy
xgboost
joblib
jupyter

The complete dependency list is available in:

requirements.txt

💡 Business Interpretation

The model can help estimate house prices based on property characteristics.

Important features such as:

Overall quality

Living area

Garage capacity

Basement area

Construction year

Neighborhood

can provide useful signals about property value.

Such a model could be used as a starting point for:

Real-estate price estimation

Property valuation systems

Real-estate analytics dashboards

House recommendation systems

Automated price prediction applications

⚠️ Limitations

This project has some limitations:

The model is trained only on the provided dataset.

Real-world house prices may change over time.

Economic conditions and location-specific factors are not fully represented.

The model should not be considered a professional property valuation system.

Predictions depend heavily on the quality of input features.

👨‍💻 Author

Jayal Rami

Machine Learning / Data Analytics Project

📌 Project Type

Supervised Machine Learning
Regression
House Price Prediction
Video Link : https://drive.google.com/file/d/1D_qQ5Rkzsv69y8mQWEem8bJws_Hcb29y/view?usp=sharing
