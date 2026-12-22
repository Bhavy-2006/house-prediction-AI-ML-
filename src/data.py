"""Load the dataset, remove unreliable prices and build model features."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

NUMERIC = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
           "view", "condition", "sqft_above", "sqft_basement", "house_age",
           "renovated", "years_since_update"]
CATEGORICAL = ["city", "zipcode"]
FEATURES = NUMERIC + CATEGORICAL
SALE_YEAR = 2014  # every sale in the dataset happened in May-July 2014


def _keys(date, street, lot, above, built):
    return (date, street.strip().lower(), int(lot), int(above), int(built))


def imputed_price_keys(path=ROOT / "data" / "data.dat"):
    """Houses whose price is 0 (missing) in the raw file."""
    houses = json.loads(Path(path).read_text())["houses"]
    return {
        _keys(h["date"][:8], h["address"].split(",")[0],
              h["area"]["sqft_living/sqft_lot"].split("\\")[1],
              h["area"]["sqft_above"], h["yr_built"])
        for h in houses if h["price"] == 0
    }


def add_features(df):
    """Derived columns, shared by training and prediction."""
    df = df.copy()
    df["house_age"] = SALE_YEAR - df["yr_built"]
    df["renovated"] = (df["yr_renovated"] > 0).astype(int)
    last_update = df[["yr_built", "yr_renovated"]].max(axis=1)
    df["years_since_update"] = SALE_YEAR - last_update
    return df


def load_clean(verbose=False):
    df = pd.read_csv(ROOT / "data" / "data.csv")
    total = len(df)

    bad = imputed_price_keys()
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")
    keys = [_keys(*row) for row in zip(dates, df["street"], df["sqft_lot"],
                                       df["sqft_above"], df["yr_built"])]
    imputed = pd.Series([k in bad for k in keys], index=df.index) & (df["price"] > 0)
    missing = df["price"] <= 0
    per_sqft = df["price"] / df["sqft_living"]
    implausible = ~missing & ~imputed & ((per_sqft < 50) | (per_sqft > 2500))

    if verbose:
        print(f"Rows in data.csv:            {total}")
        print(f"  price missing (0):         {missing.sum()}")
        print(f"  price filled in earlier:   {imputed.sum()}")
        print(f"  price implausible:         {implausible.sum()}")
        print(df.loc[implausible, ["price", "sqft_living", "city", "street"]].to_string(index=False))

    df = df[~(missing | imputed | implausible)]
    df = add_features(df)
    df["zipcode"] = df["statezip"].str.split().str[-1]
    if verbose:
        print(f"Rows used for modelling:     {len(df)}")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    load_clean(verbose=True)
