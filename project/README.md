# 🛒 AI-Powered Retail Intelligence System

Turns the **Online Retail II** transaction log (UCI, 1M+ lines, 2009-2011) into decisions:

| Module | What it does | Method |
|---|---|---|
| `src/data.py` | Load + clean (duplicates, returns, non-product codes, missing descriptions) | Pandas |
| `src/segmentation.py` | Customer segments: Champions / Loyal / At Risk / Hibernating, with a recommended action each | RFM + log + StandardScaler + K-Means (k=4, silhouette/elbow shown) |
| `src/forecasting.py` | 8-week revenue forecast with an honest 13-week back-test vs naive and seasonal-naive baselines | Lag/calendar features, Ridge, Random Forest |
| `src/repurchase.py` | "Will this customer buy in the next 90 days?" (leak-free, time-based target) | Logistic Regression vs Random Forest in a sklearn Pipeline |
| `app.py` | Streamlit dashboard: KPIs, segments, products/countries, forecast, win-back list | Streamlit |
| `notebooks/ML_Assignment_Retail_Repurchase.ipynb` | Full documented analysis (cleaning, missing-data analysis, EDA, feature engineering, modelling) | the course assignment |

## Run
```bash
pip install -r requirements.txt
# put online_retail_II.csv in ./data  (https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
# or do nothing: the script downloads it from UCI
python run_pipeline.py            # writes ./outputs/*.csv|json  (a few minutes on the full data)
streamlit run app.py              # opens the dashboard
```

## Dataset
https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Design decisions worth knowing
* **No data leakage:** features use only transactions before a cutoff date; the target is purchase behaviour in the 90 days after it; train/test split happens before any fitted preprocessing, which lives inside a Pipeline.
* **Missing `Customer ID` is not imputed** (an ID cannot be estimated); those guest lines count in sales analysis but not in customer models.
* **Forecasting is judged against baselines.** With only two years of weekly data, "same week last year" is a strong competitor; the pipeline picks whichever method has the lowest back-test MAPE instead of assuming a deep-learning model is better.
