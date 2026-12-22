# House Price Prediction System

Predicts the sale price of a house in King County, Washington (USA) from its size, location and
condition. Prices are in US dollars and reflect the May to July 2014 market.

## Run it

Needs Python 3.11 or newer. Open a terminal in this folder:

    pip install -r requirements.txt
    python src/train.py          # trains and saves the model (run this first)
    streamlit run app.py         # opens the web app at http://localhost:8501

Command line prediction:

    python src/predict.py --zipcode 98103 --bedrooms 3 --sqft-above 1600

## Files

| Path | Purpose |
|---|---|
| `data/data.csv` | Main dataset (4,600 sales, 18 columns) |
| `data/data.dat` | Raw JSON version, used to find prices that were originally missing |
| `src/data.py` | Cleaning and feature engineering |
| `src/train.py` | Model comparison, evaluation, charts, saves the model |
| `src/predict.py` | Prediction function and command line tool |
| `app.py` | Streamlit web app |
| `reports/` | Metrics and charts |

## Method

1. **Cleaning.** 4,600 rows to 4,348:
   - 49 rows with price 0.
   - 199 rows whose price was 0 in the raw file but filled with an estimate in `data.csv`.
     Testing against estimates would not measure real accuracy.
   - 4 impossible prices (under $50 or over $2,500 per sq ft), e.g. a 1,180 sq ft house at $26.6M.
     This rule uses the price, so it can only be used to clean historical data.
2. **Features.** House age, renovated flag, years since last update, zipcode and city (one-hot),
   log of the size columns. The model learns log(price) because prices are skewed.
3. **Models.** Median baseline, Ridge Regression, Random Forest and Gradient Boosting, compared
   with 5-fold cross-validation on 80% of the data. The lowest RMSE wins.
4. **Test.** The winner is scored on the other 20%.

`data/output.csv` from the original upload is not used: it differs from `data.csv` in two
`sqft_living` values, and in both the number no longer equals above-ground plus basement area.

## Results (Ridge Regression)

| Measure | Cross-validation | Test set (870 houses) |
|---|---|---|
| R² | 0.87 | 0.76 |
| Median error | 10.4% | 10.1% |
| Mean absolute error | $79,000 | $83,000 |

The "likely range" shown with each estimate contained the real price for 81% of test houses.

**Why Ridge beat the tree models:** price rises fairly smoothly with log(size), with a
location multiplier for each zipcode. A linear model on log values captures that directly,
while trees need much more data to learn it across 70+ zipcodes. The tree models were only
lightly tuned.

**A problem found on the way:** without the log on size columns, Ridge wildly over-priced at least
one large house and test R² was negative. Because that fix was prompted by looking at the test
set, the test score is slightly less independent than a completely untouched one.

## Limitations

- Only King County, and only 2014 prices. It cannot value houses in India or today's market.
- Luxury houses are much harder to predict; they are rare in the data.
- No latitude/longitude or building quality grade, which would likely improve accuracy.
