import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "car_details.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "gbr_car_price_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

REFERENCE_YEAR = 2026


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract brand, model, and car_age from raw CarDekho dataset."""
    data = df.copy()
    tokens = data["name"].astype(str).str.strip().str.split()
    data["brand"] = tokens.str[0]
    data["model"] = tokens.apply(lambda parts: parts[1] if len(parts) > 1 else "Other")
    data["car_age"] = REFERENCE_YEAR - data["year"]
    return data


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)
    df = raw_df.dropna().drop_duplicates().reset_index(drop=True)
    df = prepare_features(df)

    feature_cols = [
        "brand",
        "model",
        "car_age",
        "km_driven",
        "fuel",
        "seller_type",
        "transmission",
        "owner",
    ]
    categorical_cols = ["brand", "model", "fuel", "seller_type", "transmission", "owner"]
    numeric_cols = ["car_age", "km_driven"]

    X = df[feature_cols]
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3),
                categorical_cols,
            ),
            ("num", "passthrough", numeric_cols),
        ]
    )

    gbr = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.06,
        max_depth=4,
        min_samples_split=5,
        min_samples_leaf=3,
        subsample=0.85,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=gbr,
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # Extract top feature importances from the fitted GradientBoostingRegressor
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    fitted_gbr = pipeline.named_steps["regressor"].regressor_
    feature_names = fitted_preprocessor.get_feature_names_out()
    importances = fitted_gbr.feature_importances_

    top_features = sorted(
        [
            {
                "feature": name.replace("cat__", "").replace("num__", ""),
                "importance": round(float(imp), 4),
            }
            for name, imp in zip(feature_names, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )[:10]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    metadata = {
        "reference_year": REFERENCE_YEAR,
        "dataset_rows_raw": int(len(raw_df)),
        "dataset_rows_clean": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": {
            "r2_score": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
        },
        "options": {
            "brands": sorted(df["brand"].unique().tolist()),
            "brand_models": {
                brand: sorted(group["model"].unique().tolist())
                for brand, group in df.groupby("brand")
            },
            "fuels": sorted(df["fuel"].unique().tolist()),
            "seller_types": sorted(df["seller_type"].unique().tolist()),
            "transmissions": sorted(df["transmission"].unique().tolist()),
            "owners": [
                "First Owner",
                "Second Owner",
                "Third Owner",
                "Fourth & Above Owner",
                "Test Drive Car",
            ],
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
            "km_min": int(df["km_driven"].min()),
            "km_max": int(df["km_driven"].max()),
        },
        "top_features": top_features,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete!")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE:      {mae:,.2f}")
    print(f"RMSE:     {rmse:,.2f}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
