"""Predict a house price, from Python or the command line."""
import argparse

import joblib
import pandas as pd

from data import FEATURES, ROOT, add_features

MODEL_PATH = ROOT / "models" / "house_price_model.joblib"


def load_bundle():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run: python src/train.py")
    return joblib.load(MODEL_PATH)


def predict(bundle, house):
    """house: dict of raw inputs. Returns (estimate, low, high, warnings)."""
    zipcode = str(house["zipcode"])
    if zipcode not in bundle["zips"]:
        raise ValueError(f"Unknown zipcode {zipcode}: the model only knows King County, WA")
    row = dict(house, zipcode=zipcode, city=bundle["zips"][zipcode],
               sqft_living=house["sqft_above"] + house["sqft_basement"])
    if row["sqft_above"] <= 0 or row["sqft_lot"] <= 0:
        raise ValueError("Area above ground and lot size must be greater than 0")

    warnings = [
        f"{name} = {row[name]:,.0f} is outside the training range ({lo:,.0f} to {hi:,.0f})"
        for name, (lo, hi) in bundle["limits"].items() if not lo <= row[name] <= hi
    ]
    X = add_features(pd.DataFrame([row]))[FEATURES]
    price = float(bundle["model"].predict(X)[0])
    return price, price * bundle["low"], price * bundle["high"], warnings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zipcode", required=True)
    p.add_argument("--bedrooms", type=int, default=3)
    p.add_argument("--bathrooms", type=float, default=2.25)
    p.add_argument("--sqft-above", type=int, default=1600)
    p.add_argument("--sqft-basement", type=int, default=0)
    p.add_argument("--sqft-lot", type=int, default=7500)
    p.add_argument("--floors", type=float, default=1.5)
    p.add_argument("--waterfront", type=int, choices=[0, 1], default=0)
    p.add_argument("--view", type=int, choices=range(5), default=0)
    p.add_argument("--condition", type=int, choices=range(1, 6), default=3)
    p.add_argument("--yr-built", type=int, default=1975)
    p.add_argument("--yr-renovated", type=int, default=0, help="0 if never")
    try:
        price, low, high, warnings = predict(load_bundle(), vars(p.parse_args()))
    except ValueError as e:
        raise SystemExit(f"Error: {e}")
    print(f"Estimated price: ${price:,.0f}")
    print(f"Likely range:    ${low:,.0f} to ${high:,.0f}")
    for w in warnings:
        print("Warning:", w)


if __name__ == "__main__":
    main()
