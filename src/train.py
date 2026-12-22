"""Compare models with cross-validation, test the best one and save it."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data import CATEGORICAL, FEATURES, NUMERIC, ROOT, load_clean

SEED = 42
# Size columns are skewed. Without a log, Ridge badly over-prices very large homes.
LOG_COLUMNS = ["sqft_living", "sqft_lot", "sqft_above"]


def make_model(estimator):
    log_scale = Pipeline([
        ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("log", log_scale, LOG_COLUMNS),
        ("num", StandardScaler(), [c for c in NUMERIC if c not in LOG_COLUMNS]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    # Prices are very skewed, so models learn log(price).
    return TransformedTargetRegressor(
        Pipeline([("prep", prep), ("model", estimator)]),
        func=np.log, inverse_func=np.exp)


def scores(y, pred):
    return {
        "R2": r2_score(y, pred),
        "MAE": mean_absolute_error(y, pred),
        "RMSE": root_mean_squared_error(y, pred),
        "MedianError%": float(np.median(np.abs(pred - y) / y) * 100),
        "MAPE%": mean_absolute_percentage_error(y, pred) * 100,
    }


def main():
    df = load_clean(verbose=True)
    X, y = df[FEATURES], df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED)

    candidates = {
        "Baseline (median price)": DummyRegressor(strategy="median"),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.5,
            random_state=SEED, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=500, max_leaf_nodes=7,
            min_samples_leaf=10, l2_regularization=1.0, random_state=SEED),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results, oof = {}, {}
    for name, est in candidates.items():
        oof[name] = cross_val_predict(make_model(est), X_train, y_train, cv=cv)
        results[name] = scores(y_train, oof[name])

    table = pd.DataFrame(results).T
    print("\n5-fold cross-validation (training set):")
    print(table.round(3).to_string())

    best = table["RMSE"].idxmin()  # chosen on training data only; punishes big misses
    model = make_model(candidates[best]).fit(X_train, y_train)
    pred = model.predict(X_test)
    test = scores(y_test, pred)
    print(f"\nBest model: {best}")
    print("Test set:", {k: round(float(v), 3) for k, v in test.items()})

    # 80% of cross-validated predictions fell inside this range around the estimate
    low, high = np.quantile(y_train / oof[best], [0.10, 0.90])
    coverage = float(np.mean((y_test >= pred * low) & (y_test <= pred * high)))

    imp = permutation_importance(model, X_test, y_test, n_repeats=10,
                                 random_state=SEED, scoring="neg_mean_absolute_error")
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()

    reports = ROOT / "reports"
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test / 1e6, pred / 1e6, s=9, alpha=0.5)
    top = max(y_test.max(), pred.max()) / 1e6
    plt.plot([0, top], [0, top], "r--", lw=1)
    plt.xlabel("Actual price ($ million)")
    plt.ylabel("Predicted price ($ million)")
    plt.title(f"{best}: actual vs predicted (test set)")
    plt.tight_layout()
    plt.savefig(reports / "actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    (importance.tail(10) / 1000).plot.barh()
    plt.xlabel("Increase in mean error when shuffled ($ thousand)")
    plt.title("Most important features")
    plt.tight_layout()
    plt.savefig(reports / "feature_importance.png", dpi=150)
    plt.close()

    metrics = {"best_model": best, "rows": len(df), "train_rows": len(X_train),
               "test_rows": len(X_test), "cross_validation": results,
               "test": test, "range_coverage_on_test": coverage}
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    zips = df.groupby("zipcode")["city"].agg(lambda s: s.mode()[0]).to_dict()
    joblib.dump({"model": model, "name": best, "low": float(low), "high": float(high),
                 "zips": zips,
                 "limits": {c: (float(X_train[c].min()), float(X_train[c].max()))
                            for c in ["sqft_living", "sqft_lot", "bedrooms", "bathrooms"]}},
                ROOT / "models" / "house_price_model.joblib", compress=3)
    print(f"Range coverage on test set: {coverage:.1%}")
    print("Saved model to models/house_price_model.joblib")


if __name__ == "__main__":
    main()
