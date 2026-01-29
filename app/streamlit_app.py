import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/best_model.pkl")
COLUMNS_PATH = Path("models/train_columns.json")
DEFAULTS_PATH = Path("models/default_row.json")

st.set_page_config(page_title="Ames House Price Predictor", page_icon="🏠", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_columns():
    return json.loads(COLUMNS_PATH.read_text())

@st.cache_data
def load_defaults():
    return json.loads(DEFAULTS_PATH.read_text())

model = load_model()
train_columns = load_columns()
default_row = load_defaults()
with st.sidebar:
    st.header("About")
    st.write("Model: pipeline (preprocessing + estimator)")
    st.write("Metric: RMSE on log1p(SalePrice)")
    st.write("Portfolio demo app")

# ---------- UI polish ----------
st.title("🏠 Ames House Price Predictor")
st.caption("A portfolio ML app using the Kaggle House Prices dataset. Target is log1p(SalePrice).")

with st.expander("What am I editing?"):
    st.write(
        "You only edit a few high-impact features. The app fills the rest using "
        "training-set defaults (median for numeric, mode for categorical), then "
        "runs the same preprocessing pipeline used in training."
    )

st.divider()

# ---------- Inputs ----------
st.subheader("Key features")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("OverallQual (1–10)", 1, 10, int(default_row.get("OverallQual", 5)))
    gr_liv_area = st.number_input("GrLivArea (sqft)", 300, 6000, int(default_row.get("GrLivArea", 1500)), step=10)
    garage_cars = st.slider("GarageCars", 0, 5, int(default_row.get("GarageCars", 2)))

with col2:
    year_built = st.number_input("YearBuilt", 1800, 2026, int(default_row.get("YearBuilt", 2000)), step=1)
    full_bath = st.slider("FullBath", 0, 4, int(default_row.get("FullBath", 2)))
    tot_rms = st.slider("TotRmsAbvGrd", 2, 14, int(default_row.get("TotRmsAbvGrd", 6)))

st.subheader("A few categorical choices")

# Dropdown options from training defaults are better than free-text.
# For a “real” app, you’d populate options from the training data unique values.
neighborhood_options = [
    "NAmes","CollgCr","OldTown","Edwards","Somerst","NridgHt","Gilbert","Sawyer","NWAmes","SawyerW"
]
house_style_options = ["1Story","2Story","1.5Fin","SLvl","SFoyer","1.5Unf","2.5Unf","2.5Fin"]
bldg_type_options = ["1Fam","TwnhsE","Twnhs","Duplex","2fmCon"]
central_air_options = ["Y","N"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    neighborhood = st.selectbox("Neighborhood", neighborhood_options, index=0)
with c2:
    house_style = st.selectbox("HouseStyle", house_style_options, index=0)
with c3:
    bldg_type = st.selectbox("BldgType", bldg_type_options, index=0)
with c4:
    central_air = st.selectbox("CentralAir", central_air_options, index=0)

st.divider()

# ---------- Predict ----------
if st.button("Predict price", type="primary"):
    # Start from defaults (safe baseline)
    row = dict(default_row)

    # Ensure all required columns exist (in case defaults missed anything)
    for col in train_columns:
        if col not in row:
            row[col] = np.nan

    # Override with user inputs
    row["OverallQual"] = overall_qual
    row["GrLivArea"] = gr_liv_area
    row["GarageCars"] = garage_cars
    row["YearBuilt"] = year_built
    row["FullBath"] = full_bath
    row["TotRmsAbvGrd"] = tot_rms

    row["Neighborhood"] = neighborhood
    row["HouseStyle"] = house_style
    row["BldgType"] = bldg_type
    row["CentralAir"] = central_air

    input_df = pd.DataFrame([row], columns=train_columns)

    pred_log = float(model.predict(input_df)[0])
    pred_price = float(np.expm1(pred_log))

    st.success(f"Predicted Sale Price: **${pred_price:,.0f}**")

    with st.expander("See the model input row"):
        st.dataframe(input_df)

    st.caption("Note: This is an educational demo; predictions can be off for unusual houses.")
