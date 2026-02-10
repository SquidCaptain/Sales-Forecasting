# Overview

This project builds an end-to-end sales forecasting pipeline to predict monthly store sales using historical transaction data.
The objective is to improve forecast accuracy over naive baselines by applying feature engineering, time-aware validation, and ensemble machine learning models.

## Business Objective

Accurate sales forecasting enables:

- Improved inventory planning

- Better demand anticipation

- Reduced overstock and stockouts

- Data-driven operational decisions

The goal of this project is to predict monthly sales and quantify how much machine learning models improve over traditional forecasting baselines.

## Dataset

Source: Store Sales Forecasting Dataset

https://www.kaggle.com/datasets/tanayatipre/store-sales-forecasting-dataset/data

The dataset spans multiple years, allowing robust time-based validation and forecasting.

## Exploratory Data Analysis (EDA)

Initial EDA focused on:

- Sales trends over time

- Distribution of sales and profit

- Data quality checks (nulls, duplicates, anomalies)

## Feature Engineering

Time-series features were created to capture temporal patterns:

Lag Features

- sales_lag_1

- sales_lag_3

- sales_lag_6

Rolling Statistics

- sales_roll_avg_3, sales_roll_std_3

- sales_roll_avg_6, sales_roll_std_6

Temporal Encoding

- Monthly aggregation

- Encoding months to cyclical values

- Strict chronological ordering preventing data leakage

These features formed the modeling table used across all experiments.

## Train / Test Strategy

A time-based 70/30 train/test split was used instead of random sampling to reflect real-world forecasting.

This ensures realistic performance estimates and avoids information leakage.

## Baseline Models

Two baselines were established:

- Naive (Lag-1): Predict next month as last month’s sales

- Rolling Average (3M): Mean of previous 3 months

## Machine Learning Models

- Linear Regression

- Random Forest Regressor

- XGBoost Regressor

- LightGBM Regressor

- Voting Ensemble (Top 3 Models)

Note: All models were evaluated using Root Mean Squared Error (RMSE).

Model Performance Comparison
| Model	| RMSE | % Improvement vs Lag-1 |
|---|---|---|
| Voting Ensemble (Top 3) | ≈ 1210 | ~37% |
| LightGBM | 1211.83 | 37.13% |
| Random Forest | 1213.36 | 37.05% |
| XGBoost | 1227.05 | 36.34% |
| Linear Regression | 1246.09 | 35.35% |
| Rolling Avg (3M) | 1610.34 | 16.45% |
| Naive (Lag-1) | 1927.49 | 0% |

Key Insights:

- All ML models significantly outperformed naive forecasting approaches

- Linear Regression performed competitively

- The top-3 voting ensemble delivered the best accuracy and stability

## Final Model Selection

A Voting Regressor combining LightGBM, Random Forest, and XGBoost was selected as the final model

## Visualization

The final model’s predictions closely track actual sales trends, demonstrating strong generalization to unseen future periods.

## Technologies Used

- Python

- Pandas / NumPy

- Scikit-learn

- XGBoost

- LightGBM

- Matplotlib / Seaborn