"""Run the whole analysis and write everything the dashboard needs into ./outputs.

Usage:  python run_pipeline.py [optional/path/to/online_retail_II.csv]
"""
import json
import sys

import pandas as pd

from src.data import clean, customer_tables, load_raw
from src.forecasting import backtest, forecast_future, weekly_revenue
from src.repurchase import train_and_score
from src.segmentation import rfm_table, segment

OUT = 'outputs'


def main(path=None):
    import os
    os.makedirs(OUT, exist_ok=True)

    print('1/5 Loading and cleaning ...')
    raw = load_raw(path)
    sales, returns, report = clean(raw)
    sales_c, returns_c = customer_tables(sales, returns)
    print('   ', report)

    print('2/5 Sales analysis ...')
    kpis = {'revenue': float(sales['Revenue'].sum()), 'orders': int(sales['Invoice'].nunique()),
            'customers': int(sales_c['CustomerID'].nunique()), 'products': int(sales['StockCode'].nunique()),
            'avg_order_value': float(sales.groupby('Invoice')['Revenue'].sum().mean()),
            'date_from': str(sales['InvoiceDate'].min().date()), 'date_to': str(sales['InvoiceDate'].max().date()),
            **report}
    sales.groupby(sales['InvoiceDate'].dt.to_period('M').astype(str)).agg(
        Revenue=('Revenue', 'sum'), Orders=('Invoice', 'nunique')).reset_index().rename(
        columns={'InvoiceDate': 'Month'}).to_csv(f'{OUT}/monthly_sales.csv', index=False)
    sales.groupby('Country').agg(Revenue=('Revenue', 'sum'), Orders=('Invoice', 'nunique')).sort_values(
        'Revenue', ascending=False).reset_index().to_csv(f'{OUT}/country_sales.csv', index=False)
    (sales.groupby(['StockCode', 'Description']).agg(Revenue=('Revenue', 'sum'), Units=('Quantity', 'sum'),
                                                     Orders=('Invoice', 'nunique'))
          .sort_values('Revenue', ascending=False).head(50).reset_index().to_csv(f'{OUT}/top_products.csv', index=False))
    sales.groupby('DayOfWeek')['Revenue'].sum().reset_index().to_csv(f'{OUT}/weekday_sales.csv', index=False)

    print('3/5 Customer segmentation ...')
    seg, seg_summary, sil = segment(rfm_table(sales_c))
    seg.reset_index().to_csv(f'{OUT}/segments.csv', index=False)
    seg_summary.reset_index().to_csv(f'{OUT}/segment_summary.csv', index=False)
    sil.to_csv(f'{OUT}/silhouette.csv', index=False)

    print('4/5 Sales forecasting ...')
    weekly = weekly_revenue(sales)
    table, pred_df = backtest(weekly)
    best = table.index[0]
    fut = forecast_future(weekly, best)
    table.reset_index().rename(columns={'index': 'Method'}).to_csv(f'{OUT}/forecast_backtest.csv', index=False)
    pred_df.reset_index().rename(columns={'index': 'Week'}).to_csv(f'{OUT}/forecast_backtest_series.csv', index=False)
    pd.concat([weekly.rename('Actual'), fut]).reset_index().rename(columns={'index': 'Week'}).to_csv(
        f'{OUT}/forecast_future.csv', index=False)

    print('5/5 Repurchase model ...')
    metrics, scores = train_and_score(sales_c, returns_c)
    scores = scores.merge(seg[['Segment']].reset_index(), on='CustomerID', how='left')
    scores.to_csv(f'{OUT}/repurchase_scores.csv', index=False)

    kpis['best_forecast_method'] = best
    with open(f'{OUT}/kpis.json', 'w') as f:
        json.dump(kpis, f, indent=2)
    with open(f'{OUT}/model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print('\nDone. Backtest (last 13 weeks):')
    print(table.round(2))
    print('\nRepurchase model:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items() if k != 'cv_auc'})
    print('\nNow run:  streamlit run app.py')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
