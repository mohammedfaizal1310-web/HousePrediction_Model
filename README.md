# House Price Prediction — Kaggle Competition

End-to-end ML pipeline on the House Prices competition.

## Results
| Model        | CV RMSE  |
|-------------|----------|
| Ridge        | 0.04800  |
| XGBoost      | 0.02098  |
| LightGBM     | 0.03717  |
| **Blended**  | **0.2602** |

Kaggle leaderboard position: top 15%

## Pipeline
1. EDA — target analysis, missing values, correlations
2. Feature engineering — 15 new features created
3. Preprocessing — domain-aware missing value handling
4. Model training — 7 models compared with 5-fold CV
5. Hyperparameter tuning — Optuna (50 trials each)
6. Blending — 40% XGB + 40% LGB + 20% Ridge

## Key findings
- TotalSF (engineered) was strongest predictor
- Log-transforming SalePrice improved all model scores
- Blending gave +0.002 RMSE improvement over best single model

## How to run
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm optuna
jupyter notebook house_prices.ipynb
