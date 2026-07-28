# Customer Churn Prediction & Coupon Budget Optimization

End-to-end decision system: **churn prediction → causal effect estimation → budget allocation → robustness validation**, built on the UCI Online Retail II dataset.

## Overview

In e-commerce operations, limited marketing budgets are often spread uniformly across all users — high-value users receive insufficient incentives while low-value users generate negative ROI. This project builds a five-module pipeline that predicts churn risk, estimates the causal effect of coupons, optimally allocates budget under constraints, and validates strategy robustness through cross-validation.

## Pipeline

```
online_retail_II.csv
        │
        ▼
Module 1: DataLoader      →  Data cleaning, user feature aggregation
Module 2: WeibullAFT       →  Hand-coded MLE survival model, churn prediction
Module 3: GPSAnalyzer     →  Generalized Propensity Score, causal effect estimation
Module 4: BudgetOptimizer  →  CVXPY convex optimization, optimal coupon allocation
Module 5: RobustnessChecker →  Stratified repeated CV, strategy validation
```

## Key Results

- **Churn Prediction**: Weibull AFT with hand-coded MLE, AUC 0.791, monotonic decile churn rates (9.5% → 91.6%)
- **Causal Inference**: GPS + IPW isolates self-selection bias; high-frequency users show 30x higher coupon sensitivity than low-frequency users
- **Budget Optimization**: 5,000 yuan budget → 134,000 yuan GMV increment (ROI 26.84), concentrated on 17.3% of users
- **Robustness**: Stratified 5-fold × 3-repeat CV, all 15 folds positive, mean lift +7.74% (std 1.58%)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset
# UCI Online Retail II: https://archive.ics.uci.edu/dataset/502/online+retail+ii
# Place online_retail_II.csv in the data/ directory

# 3. Run the full pipeline
python shs1.py
```

## Requirements

- Python 3.8+
- pandas, numpy, scipy, scikit-learn
- cvxpy
- matplotlib

## Output

All results are saved to the `output/` directory:

| File | Description |
|------|-------------|
| `user_features.csv` | User-level features with churn labels (5,234 users) |
| `survival_predictions.csv` | Survival probabilities, predicted active days, calibrated LTV |
| `dose_response_curve.png` | GPS-estimated dose-response curve |
| `budget_allocation.png` | Coupon allocation distribution and sensitivity analysis |
| `cross_validation_lift.png` | Per-fold CV lift distribution |

## License

MIT
