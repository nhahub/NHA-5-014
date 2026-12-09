"""AI-Powered Retail Intelligence – Streamlit dashboard.

Run the pipeline first (python run_pipeline.py), then:  streamlit run app.py
"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

OUT = 'outputs'
st.set_page_config(page_title='Retail Intelligence', page_icon='🛒', layout='wide')


@st.cache_data
def load(name):
    return pd.read_csv(os.path.join(OUT, name))


@st.cache_data
def load_json(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


if not os.path.exists(os.path.join(OUT, 'kpis.json')):
    st.error('No results found. Run `python run_pipeline.py` first to generate the files in ./outputs.')
    st.stop()

kpis = load_json('kpis.json')
metrics = load_json('model_metrics.json')

st.title('🛒 AI-Powered Retail Intelligence System')
st.caption(f"Online Retail II · {kpis['date_from']} → {kpis['date_to']}")

tab_over, tab_seg, tab_prod, tab_fc, tab_risk = st.tabs(
    ['📊 Overview', '👥 Customer segments', '📦 Products & countries', '🔮 Sales forecast', '⚠️ Repurchase risk'])

# ------------------------------------------------------------------ Overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Revenue', f"£{kpis['revenue']:,.0f}")
    c2.metric('Orders', f"{kpis['orders']:,}")
    c3.metric('Identified customers', f"{kpis['customers']:,}")
    c4.metric('Avg order value', f"£{kpis['avg_order_value']:,.0f}")

    monthly = load('monthly_sales.csv').set_index('Month')
    st.subheader('Monthly revenue')
    st.line_chart(monthly['Revenue'])
    left, right = st.columns(2)
    with left:
        st.subheader('Monthly orders')
        st.bar_chart(monthly['Orders'])
    with right:
        st.subheader('Revenue by weekday')
        wd = load('weekday_sales.csv')
        order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        wd['DayOfWeek'] = pd.Categorical(wd['DayOfWeek'], categories=order, ordered=True)
        st.bar_chart(wd.sort_values('DayOfWeek').set_index('DayOfWeek')['Revenue'])
    st.info(f"Data quality: {kpis['duplicates_removed']:,} duplicates removed; "
            f"{kpis['guest_share']:.1%} of sales lines are guest checkouts (no Customer ID) and are excluded from customer-level models.")

# ------------------------------------------------------------------ Segments
with tab_seg:
    summary = load('segment_summary.csv')
    segs = load('segments.csv')
    st.subheader('Segment summary (RFM + K-Means, k = 4)')
    show = summary.copy()
    show['Revenue_Share'] = (show['Revenue_Share'] * 100).round(1).astype(str) + '%'
    st.dataframe(show.round(1), use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader('Customers per segment')
        st.bar_chart(summary.set_index('Segment')['Customers'])
    with right:
        st.subheader('Revenue share per segment')
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.pie(summary['Total_Revenue'], labels=summary['Segment'], autopct='%1.0f%%', startangle=90)
        st.pyplot(fig)

    st.subheader('Explore a segment')
    chosen = st.selectbox('Segment', summary['Segment'])
    st.write(summary.loc[summary['Segment'] == chosen, 'Recommended_Action'].iloc[0])
    st.dataframe(segs[segs['Segment'] == chosen].sort_values('Monetary', ascending=False).head(200),
                 use_container_width=True, hide_index=True)
    st.download_button('Download this segment (CSV)', segs[segs['Segment'] == chosen].to_csv(index=False),
                       file_name=f'segment_{chosen}.csv')

    with st.expander('How was k chosen?'):
        sil = load('silhouette.csv')
        st.line_chart(sil.set_index('k')['silhouette'])
        st.caption('Silhouette is highest at k=2 (a trivial "good vs bad" split); k=4 is used because it gives actionable business groups.')

# ------------------------------------------------------------------ Products
with tab_prod:
    prods = load('top_products.csv')
    ctry = load('country_sales.csv')
    left, right = st.columns(2)
    with left:
        st.subheader('Top 15 products by revenue')
        st.bar_chart(prods.head(15).set_index('Description')['Revenue'])
    with right:
        st.subheader('Top 10 countries by revenue')
        st.bar_chart(ctry.head(10).set_index('Country')['Revenue'])
    st.dataframe(prods, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ Forecast
with tab_fc:
    st.subheader('Weekly revenue forecast')
    fut = load('forecast_future.csv')
    fut['Week'] = pd.to_datetime(fut['Week'])
    fut = fut.set_index('Week')
    st.caption(f"Method with the best back-test error: **{kpis['best_forecast_method']}**")
    st.line_chart(fut.tail(40))

    st.subheader('Back-test on the last 13 weeks (honest comparison with simple baselines)')
    bt = load('forecast_backtest.csv')
    st.dataframe(bt.round(2), use_container_width=True, hide_index=True)
    series = load('forecast_backtest_series.csv')
    series['Week'] = pd.to_datetime(series['Week'])
    st.line_chart(series.set_index('Week'))
    st.warning('Weekly revenue is strongly seasonal and the dataset only covers two years, so forecast errors can be large '
               'around the Christmas peak and the holiday shutdown. Use the numbers for planning ranges, not exact targets.')

# ------------------------------------------------------------------ Risk
with tab_risk:
    st.subheader('Who is likely to buy in the next 90 days?')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Model', metrics['model'])
    c2.metric('Test ROC-AUC', f"{metrics['roc_auc']:.3f}")
    c3.metric('Test accuracy', f"{metrics['accuracy']:.1%}", f"baseline {metrics['majority_baseline_accuracy']:.1%}")
    c4.metric('Precision / Recall', f"{metrics['precision']:.0%} / {metrics['recall']:.0%}")

    scores = load('repurchase_scores.csv')
    threshold = st.slider('Flag customers whose repurchase probability is below', 0.05, 0.95, 0.30, 0.05)
    min_value = st.number_input('Only customers with total spend above (£)', min_value=0, value=500, step=100)
    flagged = scores[(scores['Repurchase_Probability'] < threshold) & (scores['Monetary'] >= min_value)]
    st.write(f'**{len(flagged):,}** valuable customers at risk (£{flagged["Monetary"].sum():,.0f} historical revenue).')
    st.dataframe(flagged.sort_values('Monetary', ascending=False).head(300), use_container_width=True, hide_index=True)
    st.download_button('Download win-back list (CSV)', flagged.to_csv(index=False), file_name='winback_list.csv')

    st.subheader('Look up one customer')
    cid = st.number_input('Customer ID', min_value=int(scores['CustomerID'].min()),
                          max_value=int(scores['CustomerID'].max()), value=int(scores['CustomerID'].iloc[0]))
    row = scores[scores['CustomerID'] == cid]
    if row.empty:
        st.info('Customer not found.')
    else:
        r = row.iloc[0]
        st.write(f"Repurchase probability: **{r['Repurchase_Probability']:.0%}** · Segment: **{r['Segment']}** · "
                 f"Recency {r['Recency']:.0f} days · Orders {r['Frequency']:.0f} · Spend £{r['Monetary']:,.0f}")
