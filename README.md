# Used Car Price Prediction (Gradient Boosting Regressor)

A simple, user-friendly machine learning web app that predicts the resale price of a used car using **scikit-learn's `GradientBoostingRegressor`**.

## Project Structure

- `data/car_details.csv` — Used car listings dataset (CarDekho dataset from GitHub).
- `train_model.py` — Data preprocessing, feature engineering (`brand`, `car_age`), model training with `GradientBoostingRegressor` + `TransformedTargetRegressor` (log-target), evaluation, and artifact export.
- `models/gbr_car_price_model.joblib` — Trained scikit-learn pipeline.
- `models/model_metadata.json` — Saved evaluation metrics, dropdown options, and top feature importances.
- `app.py` — Simple, interactive Streamlit frontend for predicting used car prices.

## Setup & Run

1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model (optional if `models/gbr_car_price_model.joblib` already exists):
   ```bash
   python train_model.py
   ```

3. Launch the web app:
   ```bash
   streamlit run app.py
   ```
