# Multi-Model Trading Strategy with SHAP Explainability

A systematic comparison of five classification models for next-day equity direction prediction, extended with a full SHAP explainability layer to test whether the models are learning real signal or fitting noise.

## Why this project

Most trading strategy notebooks pick one model, report a backtest result, and stop. That tells you nothing about whether the result is robust or whether the model just got lucky on one dataset. This project trains five different model families on identical data and features, evaluates them on the same honest scorecard including transaction costs, and then asks the harder question: do these models agree on what matters, and can their predictions be trusted at the individual level?

## What it does

**Model comparison**
Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost are trained on eleven hand-engineered technical indicators (RSI, MACD, Bollinger Bands, ATR, and others), using identical train/test splits and matched hyperparameter budgets so the comparison is fair.

**Evaluation**
Models are scored on accuracy, ROC-AUC, and backtested Sharpe ratio and maximum drawdown against a buy-and-hold benchmark. Transaction costs and turnover are deducted from the backtest, not added as an afterthought. Robustness is tested across multiple tickers to separate genuine directional edge from single-window overfitting.

**SHAP explainability layer**
A TreeExplainer is applied across all four tree-based models, with a custom normalisation function to reconcile the different output shapes between scikit-learn's Random Forest and the gradient boosting libraries. Three levels of explanation are produced: global feature importance (mean absolute SHAP values), beeswarm plots showing direction and magnitude of feature effects, and local waterfall explanations for individual predictions.

**Model agreement diagnostic**
Spearman rank correlation is computed across the four models' feature importance rankings. If independently trained models agree on which features matter, that is evidence of real underlying structure. If they disagree, each model is likely fitting different noise in the data, and the SHAP explanations — however clean they look — are explaining how the model overfit, not what the market actually does.

## Key techniques

XGBoost, LightGBM, CatBoost, Random Forest, Logistic Regression · feature engineering (RSI, MACD, Bollinger Bands, ATR) · walk-forward backtesting · transaction cost modelling · SHAP TreeExplainer · global/local explainability · Spearman rank correlation as a stability diagnostic

## How to run

```bash
git clone https://github.com/amoscotk0/multi-model-trading-shap.git
cd multi-model-trading-shap
pip install -r requirements.txt
jupyter notebook notebooks/multi_model_trading_shap.ipynb
```

## Data note

Uses publicly available historical equity price data via the `yfinance` API. No synthetic data is used in this project.

## Repository structure

```
multi-model-trading-shap/
├── notebooks/
│   └── multi_model_trading_shap.ipynb
├── src/
│   └── (feature engineering, SHAP normalisation helpers)
├── outputs/
│   └── (NAV comparison chart, SHAP beeswarm, waterfall plots)
├── requirements.txt
└── README.md
```
