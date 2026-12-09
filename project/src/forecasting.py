"""Weekly revenue forecasting: honest back-test against simple baselines, then an 8-week forecast."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

TEST_WEEKS = 13
HORIZON = 8


def weekly_revenue(sales):
    s = sales.set_index('InvoiceDate')['Revenue'].resample('W').sum()
    return s.iloc[1:-1]                      # first and last weeks are partial -> drop


def _calendar(idx):
    woy = idx.isocalendar().week.astype(int).to_numpy()
    return pd.DataFrame({'woy_sin': np.sin(2 * np.pi * woy / 52), 'woy_cos': np.cos(2 * np.pi * woy / 52),
                         'month': idx.month}, index=idx)


def _lag_features(series):
    f = pd.DataFrame({'lag1': series.shift(1), 'lag2': series.shift(2), 'lag4': series.shift(4),
                      'roll4': series.shift(1).rolling(4).mean()}, index=series.index)
    return pd.concat([f, _calendar(series.index)], axis=1)


def _metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {'MAE': mean_absolute_error(y, p), 'RMSE': float(np.sqrt(mean_squared_error(y, p))),
            'MAPE_%': float(np.mean(np.abs((y - p) / y)) * 100)}


def backtest(weekly, test_weeks=TEST_WEEKS):
    train, test = weekly.iloc[:-test_weeks], weekly.iloc[-test_weeks:]
    results, preds = {}, {}

    preds['Naive (last week)'] = weekly.shift(1).loc[test.index]
    seasonal = weekly.shift(52)
    preds['Seasonal naive (same week last year)'] = seasonal.loc[test.index]
    growth = (train.iloc[-8:].sum() / train.shift(52).iloc[-8:].sum()) if train.shift(52).iloc[-8:].notna().all() else 1.0
    preds['Seasonal naive x growth'] = seasonal.loc[test.index] * growth

    feats = _lag_features(weekly).dropna()
    Xtr, ytr = feats.loc[feats.index.isin(train.index)], train.loc[feats.index[feats.index.isin(train.index)]]
    Xte = feats.loc[test.index]
    for name, model in {'Ridge (lag features)': Ridge(alpha=1.0),
                        'Random Forest (lag features)': RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)}.items():
        model.fit(Xtr, np.log1p(ytr))
        preds[name] = pd.Series(np.expm1(model.predict(Xte)), index=test.index)

    for name, p in preds.items():
        ok = p.notna()
        if ok.sum() == len(test):
            results[name] = _metrics(test, p)
    table = pd.DataFrame(results).T.sort_values('MAPE_%')
    pred_df = pd.DataFrame({'Actual': test, **{k: v for k, v in preds.items() if k in table.index}})
    return table, pred_df


def forecast_future(weekly, method, horizon=HORIZON):
    """Forecast `horizon` weeks past the end of the data with the chosen method."""
    future_idx = pd.date_range(weekly.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq='W')
    if method.startswith('Seasonal naive'):
        vals = []
        for d in future_idx:
            ref = d - pd.Timedelta(weeks=52)
            vals.append(weekly.get(ref, np.nan))
        out = pd.Series(vals, index=future_idx)
        if method.endswith('growth'):
            last, prev = weekly.iloc[-8:].sum(), weekly.shift(52).iloc[-8:].sum()
            out = out * (last / prev if prev > 0 else 1.0)
        return out.rename('Forecast')
    if method.startswith('Naive'):
        return pd.Series(weekly.iloc[-1], index=future_idx, name='Forecast')

    feats = _lag_features(weekly).dropna()
    model = Ridge(alpha=1.0) if method.startswith('Ridge') else RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)
    model.fit(feats, np.log1p(weekly.loc[feats.index]))
    hist = weekly.copy()
    vals = []
    for d in future_idx:
        hist.loc[d] = np.nan
        row = _lag_features(hist).loc[[d]]
        p = float(np.expm1(model.predict(row))[0])
        hist.loc[d] = p
        vals.append(p)
    return pd.Series(vals, index=future_idx, name='Forecast')
