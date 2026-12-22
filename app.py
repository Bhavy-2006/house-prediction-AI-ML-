"""Web app: streamlit run app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import MODEL_PATH, load_bundle, predict  # noqa: E402

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")


@st.cache_resource
def bundle_for(modified):
    return load_bundle()


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python src/train.py` first.")
    st.stop()
bundle = bundle_for(MODEL_PATH.stat().st_mtime)
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())

st.title("House Price Prediction System")
st.caption("King County, Washington (USA) · based on sales from May to July 2014 · prices in US dollars")

predict_tab, model_tab = st.tabs(["Predict a price", "Model performance"])

with predict_tab:
    with st.form("house"):
        a, b, c = st.columns(3)
        zips = sorted(bundle["zips"])
        zipcode = a.selectbox("Zipcode", zips, index=zips.index("98103"),
                              format_func=lambda z: f"{z} · {bundle['zips'][z]}")
        bedrooms = a.number_input("Bedrooms", 0, 10, 3)
        bathrooms = a.number_input("Bathrooms", 0.0, 8.0, 2.25, 0.25)
        floors = a.selectbox("Floors", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=1)
        sqft_above = b.number_input("Area above ground (sq ft)", 300, 10000, 1600, 50)
        sqft_basement = b.number_input("Basement area (sq ft)", 0, 5000, 0, 50)
        sqft_lot = b.number_input("Lot size (sq ft)", 500, 1100000, 7500, 250)
        waterfront = b.checkbox("Waterfront property")
        yr_built = c.number_input("Year built", 1900, 2014, 1975)
        yr_renovated = c.number_input("Year renovated (0 if never)", 0, 2014, 0)
        condition = c.slider("Condition (1 poor, 5 excellent)", 1, 5, 3)
        view = c.slider("View (0 none, 4 excellent)", 0, 4, 0)
        submitted = st.form_submit_button("Predict price", type="primary")

    if submitted:
        if 0 < yr_renovated < yr_built:
            st.error("The renovation year cannot be before the year the house was built.")
        else:
            price, low, high, warnings = predict(bundle, dict(
                zipcode=zipcode, bedrooms=bedrooms, bathrooms=bathrooms, floors=floors,
                sqft_above=sqft_above, sqft_basement=sqft_basement, sqft_lot=sqft_lot,
                waterfront=int(waterfront), view=view, condition=condition,
                yr_built=yr_built, yr_renovated=yr_renovated))
            x, y = st.columns(2)
            x.metric("Estimated price", f"${price:,.0f}")
            # "$" is escaped so Streamlit does not read it as math
            y.metric("Likely range (about 8 in 10 houses)", f"\\${low:,.0f} to \\${high:,.0f}")
            for w in warnings:
                st.warning(f"Less reliable estimate: {w}")

with model_tab:
    test = metrics["test"]
    st.subheader(f"Selected model: {metrics['best_model']}")
    a, b, c = st.columns(3)
    a.metric("R² on unseen houses", f"{test['R2']:.2f}")
    b.metric("Typical (median) error", f"{test['MedianError%']:.1f}%")
    c.metric("Mean absolute error", f"${test['MAE']:,.0f}")
    st.caption(f"Trained on {metrics['train_rows']:,} houses, tested on {metrics['test_rows']:,}.")
    st.write("Model comparison (5-fold cross-validation on training data)")
    st.dataframe(pd.DataFrame(metrics["cross_validation"]).T.round(3), width="stretch")
    a, b = st.columns(2)
    a.image(str(ROOT / "reports" / "actual_vs_predicted.png"))
    b.image(str(ROOT / "reports" / "feature_importance.png"))
