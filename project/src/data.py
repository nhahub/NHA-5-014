"""Loading and cleaning of the Online Retail II dataset (same logic as the assignment notebook)."""
import os
import zipfile
import urllib.request

import numpy as np
import pandas as pd

DATA_CANDIDATES = ['data/online_retail_II.csv', 'data/online_retail_II.xlsx',
                   'online_retail_II.csv', 'online_retail_II.xlsx']
UCI_ZIP_URL = 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'


def load_raw(path=None):
    """Read the raw file. Order: explicit path -> local candidates -> download from UCI."""
    paths = [path] if path else DATA_CANDIDATES
    for p in paths:
        if p and os.path.exists(p):
            print('Loading', p)
            if p.endswith('.csv'):
                return pd.read_csv(p)
            return pd.concat(pd.read_excel(p, sheet_name=None).values(), ignore_index=True)

    print('No local file found -> downloading from UCI ...')
    os.makedirs('data', exist_ok=True)
    zip_path, _ = urllib.request.urlretrieve(UCI_ZIP_URL, 'data/online_retail_II.zip')
    with zipfile.ZipFile(zip_path) as z:
        z.extractall('data')
    xlsx = [f for f in os.listdir('data') if f.lower().endswith('.xlsx')][0]
    raw = pd.concat(pd.read_excel(os.path.join('data', xlsx), sheet_name=None).values(), ignore_index=True)
    raw.to_csv('data/online_retail_II.csv', index=False)
    return raw


def clean(raw):
    """Return (sales, returns, report). `sales` = valid product sales lines, `returns` = cancellation lines."""
    report = {'raw_rows': len(raw)}
    df = raw.drop_duplicates().copy()
    report['duplicates_removed'] = len(raw) - len(df)

    df = df.rename(columns={'InvoiceNo': 'Invoice', 'Customer ID': 'CustomerID', 'Price': 'UnitPrice'})
    df['Invoice'] = df['Invoice'].astype(str).str.strip()
    df['StockCode'] = df['StockCode'].astype(str).str.strip().str.upper()
    df['Description'] = df['Description'].astype('string').str.strip().str.upper()
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['CustomerID'] = pd.to_numeric(df['CustomerID'], errors='coerce').astype('Int64')

    # Missing descriptions: recover from the product code, drop what is still unknown
    lookup = df.dropna(subset=['Description']).groupby('StockCode')['Description'].agg(lambda s: s.mode().iat[0])
    df['Description'] = df['Description'].fillna(df['StockCode'].map(lookup))
    n = len(df)
    df = df.dropna(subset=['Description'])
    report['description_rows_dropped'] = n - len(df)

    is_cancel = df['Invoice'].str.startswith('C')
    returns = df[is_cancel].copy()
    sales = df[~is_cancel]
    sales = sales[(sales['Quantity'] > 0) & (sales['UnitPrice'] > 0)]
    sales = sales[sales['StockCode'].str.match(r'^\d{5}', na=False)].copy()

    sales['Revenue'] = sales['Quantity'] * sales['UnitPrice']
    sales['Year'] = sales['InvoiceDate'].dt.year
    sales['Month'] = sales['InvoiceDate'].dt.month
    sales['DayOfWeek'] = sales['InvoiceDate'].dt.day_name()
    sales['Hour'] = sales['InvoiceDate'].dt.hour
    report['clean_sales_rows'] = len(sales)
    report['guest_share'] = float(sales['CustomerID'].isna().mean())
    return sales.reset_index(drop=True), returns.reset_index(drop=True), report


def customer_tables(sales, returns):
    """Restrict to identified customers (int ids)."""
    s = sales[sales['CustomerID'].notna()].copy()
    s['CustomerID'] = s['CustomerID'].astype('int64')
    r = returns[returns['CustomerID'].notna()].copy()
    r['CustomerID'] = r['CustomerID'].astype('int64')
    return s, r
