import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gbr_car_price_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


def format_inr(amount: float) -> str:
    """Format a numeric value in Indian Rupee grouping (e.g., 4,25,000)."""
    value = max(0, int(round(amount)))
    s = str(value)
    if len(s) <= 3:
        return f"₹{s}"
    last_three = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    return f"₹{','.join(reversed(parts))},{last_three}"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def main() -> None:
    st.set_page_config(
        page_title="Used Car Price Predictor",
        page_icon="🚗",
        layout="centered",
    )

    st.title("🚗 Used Car Price Predictor")
    st.caption(
        "Estimate a car's resale value using a **Gradient Boosting Regressor** "
        "trained on real CarDekho used-car listings."
    )

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Model files not found. Please run `python train_model.py` first."
        )
        st.stop()

    model, metadata = load_artifacts()
    options = metadata["options"]
    metrics = metadata["metrics"]
    reference_year = metadata["reference_year"]

    st.subheader("Enter Car Details")

    col1, col2 = st.columns(2)

    with col1:
        brands = options["brands"]
        default_brand_idx = brands.index("Maruti") if "Maruti" in brands else 0
        brand = st.selectbox("Car Brand", brands, index=default_brand_idx)

        brand_models = options["brand_models"].get(brand, []) + ["Other"]
        car_model = st.selectbox("Car Model", brand_models, index=0)

        year = st.slider(
            "Manufacturing Year",
            min_value=options["year_min"],
            max_value=options["year_max"],
            value=min(2016, options["year_max"]),
        )

        km_driven = st.number_input(
            "Kilometers Driven",
            min_value=0,
            max_value=1_000_000,
            value=45_000,
            step=5_000,
        )

    with col2:
        fuel = st.selectbox("Fuel Type", options["fuels"], index=0)
        transmission = st.radio(
            "Transmission",
            options["transmissions"],
            horizontal=True,
        )
        seller_type = st.selectbox("Seller Type", options["seller_types"], index=0)
        owner = st.selectbox("Owner History", options["owners"], index=0)

    st.write("")
    predict_clicked = st.button(
        "Predict Selling Price",
        type="primary",
        use_container_width=True,
    )

    if predict_clicked:
        car_age = reference_year - year
        input_df = pd.DataFrame(
            [
                {
                    "brand": brand,
                    "model": car_model,
                    "car_age": car_age,
                    "km_driven": km_driven,
                    "fuel": fuel,
                    "seller_type": seller_type,
                    "transmission": transmission,
                    "owner": owner,
                }
            ]
        )

        predicted_price = float(model.predict(input_df)[0])
        lakhs = predicted_price / 100_000
        mae = float(metrics["mae"])
        low_est = max(20_000.0, predicted_price - mae)
        high_est = predicted_price + mae

        st.success(f"### Estimated Resale Price: {format_inr(predicted_price)}")
        st.markdown(
            f"**Approx. {lakhs:.2f} Lakhs** &nbsp;|&nbsp; "
            f"Expected range: **{format_inr(low_est)} – {format_inr(high_est)}**"
        )
        st.caption(
            f"Summary: {year} {brand} {car_model} • {km_driven:,} km • "
            f"{fuel} • {transmission} • {owner} ({seller_type})"
        )

    st.divider()

    with st.expander("Model Details & Performance (Gradient Boosting Regressor)"):
        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score (Test)", f"{metrics['r2_score']:.2%}")
        m2.metric("MAE", format_inr(metrics["mae"]))
        m3.metric("RMSE", format_inr(metrics["rmse"]))

        st.write(
            f"- **Algorithm:** `GradientBoostingRegressor` (with log-transformed target)\n"
            f"- **Dataset:** {metadata['dataset_rows_clean']:,} unique car listings "
            f"({metadata['train_rows']:,} train / {metadata['test_rows']:,} test)"
        )

        top_features = pd.DataFrame(metadata["top_features"])
        if not top_features.empty:
            st.write("**Top Feature Importances**")
            st.bar_chart(top_features.set_index("feature")["importance"])


if __name__ == "__main__":
    main()
