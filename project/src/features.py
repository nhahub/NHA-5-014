"""Leak-free customer features: use only transactions dated BEFORE `cutoff`."""
import numpy as np
import pandas as pd

WINDOW_DAYS = 90
CAT_COLS = ['Country', 'PreferredDay', 'LastPurchaseMonth']


def build_customer_features(hist, hist_returns, cutoff, window_days=WINDOW_DAYS):
    orders = (hist.groupby(['CustomerID', 'Invoice'])
                  .agg(OrderDate=('InvoiceDate', 'min'), OrderValue=('Revenue', 'sum'), OrderItems=('Quantity', 'sum'))
                  .reset_index())
    orders['OrderDay'] = orders['OrderDate'].dt.day_name()
    g = orders.groupby('CustomerID')

    f = pd.DataFrame({
        'Frequency': g['Invoice'].nunique(),
        'Monetary': g['OrderValue'].sum(),
        'AvgOrderValue': g['OrderValue'].mean(),
        'AvgItemsPerOrder': g['OrderItems'].mean(),
        'FirstPurchase': g['OrderDate'].min(),
        'LastPurchase': g['OrderDate'].max(),
    })
    f['UniqueProducts'] = hist.groupby('CustomerID')['StockCode'].nunique()
    f['Recency'] = (cutoff - f['LastPurchase']).dt.days
    f['Tenure'] = (cutoff - f['FirstPurchase']).dt.days
    span = (f['LastPurchase'] - f['FirstPurchase']).dt.days
    f['AvgDaysBetweenOrders'] = span / (f['Frequency'] - 1).replace(0, np.nan)
    f['IsOneTimeBuyer'] = (f['Frequency'] == 1).astype(int)

    recent = orders[orders['OrderDate'] >= cutoff - pd.Timedelta(days=window_days)].groupby('CustomerID')
    f['Orders_Last90d'] = recent['Invoice'].nunique()
    f['Revenue_Last90d'] = recent['OrderValue'].sum()
    f[['Orders_Last90d', 'Revenue_Last90d']] = f[['Orders_Last90d', 'Revenue_Last90d']].fillna(0)

    n_ret = hist_returns.groupby('CustomerID')['Invoice'].nunique()
    f['ReturnRate'] = n_ret.reindex(f.index).fillna(0) / f['Frequency']

    f['Country'] = hist.groupby('CustomerID')['Country'].agg(lambda s: s.mode().iat[0])
    f['PreferredDay'] = g['OrderDay'].agg(lambda s: s.mode().iat[0])
    f['LastPurchaseMonth'] = f['LastPurchase'].dt.month.astype(str)
    f.index = f.index.astype('int64')
    return f.drop(columns=['FirstPurchase', 'LastPurchase'])


def split_by_cutoff(sales_c, returns_c, cutoff, window_days=WINDOW_DAYS):
    end = cutoff + pd.Timedelta(days=window_days)
    hist = sales_c[sales_c['InvoiceDate'] < cutoff]
    future = sales_c[(sales_c['InvoiceDate'] >= cutoff) & (sales_c['InvoiceDate'] < end)]
    hist_ret = returns_c[returns_c['InvoiceDate'] < cutoff]
    return hist, future, hist_ret
