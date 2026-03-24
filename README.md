# Fitness Tracker Calorie Prediction

A machine learning project that predicts calories burned from fitness tracker activity data. The analysis covers the full pipeline from data cleaning and feature engineering through to hyperparameter-tuned ensemble models. Built as part of a Machine Learning Practical Exam at IIT in collaboration with Robert Gordon University.

## Overview

The dataset contains 940 daily activity records from fitness trackers, capturing step counts, distances across intensity levels, and time spent in different activity states. The goal is to build a regression model that accurately predicts calorie expenditure from these activity metrics.

## What the notebook covers

**Data Preparation**

Loaded and inspected the dataset for missing values, duplicates, and data quality issues. TotalSteps missing values were imputed using KNN imputation with related activity features. Extreme outliers in VeryActiveMinutes and FairlyActiveMinutes were capped at the 1st and 99th percentiles.

**Exploratory Data Analysis**

Analysed distributions, skewness, and kurtosis across all numerical features. A correlation heatmap identified TotalSteps, TotalDistance, and VeryActiveMinutes as the strongest predictors of calories. Highly correlated feature pairs were flagged to address multicollinearity.

**Feature Engineering**

Seven domain-specific features were created including TotalActiveMinutes, IntensityRatio, StepsPerDistance, ActiveSedentaryRatio, HighIntensityPercentage, DistanceEfficiency, and MovementConsistency. Final feature selection combined F-statistic ranking, mutual information scores, and Random Forest importance to identify the most predictive subset.

**Model Training and Optimisation**

Nine baseline models were evaluated including Linear Regression, Ridge, Lasso, Elastic Net, Decision Tree, Random Forest, Gradient Boosting, KNN, and SVR. The top three models were then tuned using RandomizedSearchCV with 3-fold cross-validation. GridSearchCV was initially used but replaced with RandomizedSearchCV to reduce training time from thousands of combinations down to 10 iterations per model.

**Evaluation**

Models were compared on RMSE, MAE, and R² across training and test sets. Residual plots and actual vs predicted scatter plots were generated for the best performing model. Feature importances were extracted from the winning ensemble model.

## Models evaluated

- Linear Regression, Ridge, Lasso, Elastic Net
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors
- Support Vector Regression
- XGBoost

## Libraries used

- Pandas, NumPy for data manipulation
- Scikit-learn for preprocessing, feature selection, and modelling
- XGBoost for gradient boosted trees
- Matplotlib, Seaborn for visualisation
- SciPy for statistical analysis

## Author

Sandali Balasooriya — AI & Data Science undergraduate at IIT  
[LinkedIn](https://www.linkedin.com/in/sandalibalasooriya)