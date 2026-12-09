"""Customer repurchase model: will the customer buy again in the next 90 days?"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import CAT_COLS, WINDOW_DAYS, build_customer_features, split_by_cutoff

RANDOM_STATE = 42


def make_preprocessor(num_cols, cat_cols, skewed_cols):
    plain = [c for c in num_cols if c not in skewed_cols]
    skew_pipe = Pipeline([('i', SimpleImputer(strategy='median')),
                          ('l', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                          ('s', StandardScaler())])
    plain_pipe = Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())])
    cat_pipe = Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                         ('o', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.02, sparse_output=False))])
    parts = [('skewed', skew_pipe, skewed_cols), ('plain', plain_pipe, plain), ('cat', cat_pipe, cat_cols)]
    return ColumnTransformer([p for p in parts if len(p[2]) > 0])


def train_and_score(sales_c, returns_c):
    """Train on a past cutoff, evaluate on a held-out customer split, then score everybody 'today'."""
    last = sales_c['InvoiceDate'].max()
    cutoff = (last - pd.Timedelta(days=WINDOW_DAYS)).normalize()
    hist, future, hist_ret = split_by_cutoff(sales_c, returns_c, cutoff)

    X = build_customer_features(hist, hist_ret, cutoff)
    y = pd.Series(X.index.isin(list(future['CustomerID'].unique())).astype(int), index=X.index)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    num_cols = [c for c in X.columns if c not in CAT_COLS]
    skewed = [c for c in num_cols if X_tr[c].skew() > 1 and X_tr[c].min() >= 0 and X_tr[c].nunique() > 2]

    def pipe(model):
        return Pipeline([('prep', make_preprocessor(num_cols, CAT_COLS, skewed)), ('model', model)])

    models = {'Logistic Regression': pipe(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
              'Random Forest': pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_depth=8,
                                                           random_state=RANDOM_STATE, n_jobs=-1))}
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = {n: cross_val_score(clone(m), X_tr, y_tr, cv=cv, scoring='roc_auc').mean() for n, m in models.items()}
    best = max(cv_auc, key=cv_auc.get)
    model = clone(models[best]).fit(X_tr, y_tr)

    pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    metrics = {'model': best, 'cv_auc': cv_auc, 'cutoff': str(cutoff.date()),
               'positive_rate': float(y.mean()), 'majority_baseline_accuracy': float(max(y_te.mean(), 1 - y_te.mean())),
               'accuracy': accuracy_score(y_te, pred), 'precision': precision_score(y_te, pred, zero_division=0),
               'recall': recall_score(y_te, pred), 'f1': f1_score(y_te, pred), 'roc_auc': roc_auc_score(y_te, proba),
               'n_train': len(X_tr), 'n_test': len(X_te)}

    # Score every customer as of today (features from ALL history, same definitions)
    today = last + pd.Timedelta(days=1)
    X_now = build_customer_features(sales_c, returns_c, today.normalize())
    scores = pd.DataFrame({'Repurchase_Probability': model.predict_proba(X_now[X.columns])[:, 1]}, index=X_now.index)
    scores = scores.join(X_now[['Recency', 'Frequency', 'Monetary', 'AvgDaysBetweenOrders']])
    scores['Overdue'] = scores['Recency'] > scores['AvgDaysBetweenOrders']
    return metrics, scores.reset_index().rename(columns={'index': 'CustomerID'})
