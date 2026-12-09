"""Customer segmentation with RFM + K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_NAMES = ['Hibernating', 'At Risk', 'Loyal', 'Champions']      # ordered from weakest to strongest
ACTIONS = {
    'Champions': 'Reward: early access, loyalty perks, ask for referrals.',
    'Loyal': 'Upsell and cross-sell; keep them engaged with regular offers.',
    'At Risk': 'Win-back campaign: personalised discount before they are lost.',
    'Hibernating': 'Low-cost reactivation e-mail; do not over-invest.',
}


def rfm_table(sales_c):
    snapshot = sales_c['InvoiceDate'].max() + pd.Timedelta(days=1)
    g = sales_c.groupby('CustomerID')
    rfm = pd.DataFrame({
        'Recency': (snapshot - g['InvoiceDate'].max()).dt.days,
        'Frequency': g['Invoice'].nunique(),
        'Monetary': g['Revenue'].sum(),
    })
    return rfm


def segment(rfm, k=4, k_range=range(2, 9), random_state=42):
    X = StandardScaler().fit_transform(np.log1p(rfm[['Recency', 'Frequency', 'Monetary']]))
    sil_rows = []
    sample = np.random.default_rng(random_state).choice(len(X), size=min(4000, len(X)), replace=False)
    for kk in k_range:
        km = KMeans(n_clusters=kk, n_init=10, random_state=random_state).fit(X)
        sil_rows.append({'k': kk, 'inertia': km.inertia_,
                         'silhouette': silhouette_score(X[sample], km.labels_[sample])})
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    out = rfm.copy()
    out['Cluster'] = km.labels_

    means = out.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    score = means['Frequency'].rank() + means['Monetary'].rank() - means['Recency'].rank()
    ordered = score.sort_values().index.tolist()
    names = SEGMENT_NAMES if k == len(SEGMENT_NAMES) else [f'Segment {i + 1}' for i in range(k)]
    mapping = {c: names[i] for i, c in enumerate(ordered)}
    out['Segment'] = out['Cluster'].map(mapping)

    summary = (out.groupby('Segment').agg(Customers=('Recency', 'size'), Avg_Recency=('Recency', 'mean'),
                                          Avg_Frequency=('Frequency', 'mean'), Avg_Monetary=('Monetary', 'mean'),
                                          Total_Revenue=('Monetary', 'sum')))
    summary['Revenue_Share'] = summary['Total_Revenue'] / summary['Total_Revenue'].sum()
    summary['Recommended_Action'] = [ACTIONS.get(s, '') for s in summary.index]
    return out.drop(columns='Cluster'), summary.sort_values('Total_Revenue', ascending=False), pd.DataFrame(sil_rows)
