"""Shared paths and functions for the 9 notebooks."""
import json
import pickle
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / 'data', ROOT / 'outputs'
PROCESSED = DATA / 'processed'
for folder in (DATA, OUT, PROCESSED):
    folder.mkdir(exist_ok=True)

RANDOM_STATE = 42
WINDOW_DAYS = 90
CAT_COLS = ['Country', 'PreferredDay', 'LastPurchaseMonth']
CV = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
BLUE, ORANGE = '#2a78d6', '#eb6834'
UCI_ZIP_URL = 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'


def load_raw():
    """Local CSV/XLSX in ./data if present, otherwise download from UCI."""
    csv, xlsx = DATA / 'online_retail_II.csv', DATA / 'online_retail_II.xlsx'
    if csv.exists():
        return pd.read_csv(csv, low_memory=False, dtype={'Invoice': str, 'StockCode': str})
    if not xlsx.exists():
        print('Downloading from UCI (a few minutes)...')
        zip_path = DATA / 'online_retail_II.zip'
        urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA)
    raw = pd.concat(pd.read_excel(xlsx, sheet_name=None, dtype={'Invoice': str, 'StockCode': str}).values(),
                    ignore_index=True)
    raw.to_csv(csv, index=False)
    return raw


def save(obj, name):
    with open(PROCESSED / f'{name}.pkl', 'wb') as f:
        pickle.dump(obj, f)


def load(name):
    path = PROCESSED / f'{name}.pkl'
    if not path.exists():
        raise FileNotFoundError(f'{path.name} is missing: run the earlier notebooks first (in order 01 to 09).')
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_json(obj, name):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2)


def identified(table):
    """Only lines with a known customer."""
    t = table[table['CustomerID'].notna()].copy()
    t['CustomerID'] = t['CustomerID'].astype('int64')
    return t


def build_customer_features(hist, hist_returns, cutoff):
    """One row per customer, using ONLY transactions dated before `cutoff`."""
    orders = (hist.groupby(['CustomerID', 'Invoice'])
                  .agg(OrderDate=('InvoiceDate', 'min'), OrderValue=('Revenue', 'sum'),
                       OrderItems=('Quantity', 'sum'))
                  .reset_index())
    orders['OrderDay'] = orders['OrderDate'].dt.day_name()
    g = orders.groupby('CustomerID')

    f = pd.DataFrame({'Frequency': g['Invoice'].nunique(),
                      'Monetary': g['OrderValue'].sum(),
                      'AvgOrderValue': g['OrderValue'].mean(),
                      'AvgItemsPerOrder': g['OrderItems'].mean()})
    first, last = g['OrderDate'].min(), g['OrderDate'].max()
    f['UniqueProducts'] = hist.groupby('CustomerID')['StockCode'].nunique()
    f['Recency'] = (cutoff - last).dt.days
    f['Tenure'] = (cutoff - first).dt.days
    f['AvgDaysBetweenOrders'] = (last - first).dt.days / (f['Frequency'] - 1).replace(0, np.nan)
    f['IsOneTimeBuyer'] = (f['Frequency'] == 1).astype(int)

    recent = orders[orders['OrderDate'] >= cutoff - pd.Timedelta(days=WINDOW_DAYS)].groupby('CustomerID')
    f['Orders_Last90d'] = recent['Invoice'].nunique()
    f['Revenue_Last90d'] = recent['OrderValue'].sum()
    f[['Orders_Last90d', 'Revenue_Last90d']] = f[['Orders_Last90d', 'Revenue_Last90d']].fillna(0)

    n_returns = hist_returns.groupby('CustomerID')['Invoice'].nunique()
    f['ReturnRate'] = n_returns.reindex(f.index).fillna(0) / f['Frequency']

    f['Country'] = hist.groupby('CustomerID')['Country'].agg(lambda s: s.mode().iat[0])
    f['PreferredDay'] = g['OrderDay'].agg(lambda s: s.mode().iat[0])
    f['LastPurchaseMonth'] = last.dt.month.astype(str)
    return f


def make_pipeline(model, columns, skewed):
    """Preprocessing + model. Everything is learned from the data passed to .fit() only."""
    cat = [c for c in columns if c in CAT_COLS]
    skew = [c for c in columns if c in skewed]
    plain = [c for c in columns if c not in cat and c not in skew]
    parts = [
        ('skewed', Pipeline([('impute', SimpleImputer(strategy='median')),
                             ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                             ('scale', StandardScaler())]), skew),
        ('plain', Pipeline([('impute', SimpleImputer(strategy='median')),
                            ('scale', StandardScaler())]), plain),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                          ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.02,
                                                   sparse_output=False))]), cat),
    ]
    prep = ColumnTransformer([p for p in parts if p[2]])
    return Pipeline([('prep', prep), ('model', model)])
