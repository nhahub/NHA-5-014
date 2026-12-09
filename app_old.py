"""Retail Intelligence dashboard.   Run:  python run_all.py   then:  streamlit run app.py"""
import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parent / 'outputs'
INK, MUTED, GRID = '#0f1b2d', '#5b6b82', '#e6eaf2'
BLUE, AQUA, ORANGE, VIOLET = '#2a78d6', '#00a383', '#eb6834', '#6a4ce2'
SEG_COLORS = {'Champions': BLUE, 'Loyal': AQUA, 'At Risk': ORANGE, 'Hibernating': VIOLET}

st.set_page_config(page_title='Retail Intelligence', page_icon='📈', layout='wide')
st.markdown("""
<style>
.block-container {padding-top: 3.8rem; max-width: 1280px;}
[data-testid="stSidebar"] {background: #0f1b2d;}
[data-testid="stSidebar"] * {color: #e8eefb;}
.hero {background: linear-gradient(120deg,#0f1b2d 0%,#17335c 60%,#2a78d6 130%); border-radius: 18px;
       padding: 30px 34px; color: #fff; margin-bottom: 18px;}
.hero h1 {color:#fff; font-size: 2rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color:#cdddf7; margin: 0; font-size: 1.02rem;}
.card {background:#fff; border:1px solid #e6eaf2; border-radius:14px; padding:18px 20px; height:100%;
       box-shadow: 0 2px 10px rgba(15,27,45,.05); margin-bottom: 14px;}
.card .label {color:#5b6b82; font-size:.85rem;}
.card .value {color:#0f1b2d; font-size:1.75rem; font-weight:700; line-height:1.35;}
.card .note {color:#5b6b82; font-size:.82rem;}
.action {border-top: 4px solid var(--c); min-height: 200px;}
.action h4 {margin:0 0 4px 0; padding:0; font-size:1.02rem; color:#0f1b2d;}
</style>""", unsafe_allow_html=True)

NEEDED = ['kpis.json', 'model_metrics.json', 'monthly_sales.csv', 'country_sales.csv', 'top_products.csv',
          'weekday_sales.csv', 'forecast_backtest.csv', 'forecast_backtest_series.csv', 'forecast_future.csv',
          'segments.csv', 'segment_summary.csv', 'silhouette.csv', 'two_stage_comparison.csv',
          'model_comparison.csv', 'repurchase_scores.csv', 'roc_curve.csv', 'feature_importance.csv']
missing = [n for n in NEEDED if not (OUT / n).exists()]
if missing:
    st.error('Results are not ready. Run `python run_all.py` first. Missing: ' + ', '.join(missing))
    st.stop()


@st.cache_data
def csv(name, modified):
    return pd.read_csv(OUT / name)


def data(name):
    return csv(name, (OUT / name).stat().st_mtime)


kpis = json.loads((OUT / 'kpis.json').read_text())
metrics = json.loads((OUT / 'model_metrics.json').read_text())


def money(v):
    if abs(v) >= 1e6:
        return f'£{v / 1e6:,.2f}M'
    if abs(v) >= 1e4:
        return f'£{v / 1e3:,.0f}K'
    return f'£{v:,.0f}'


def card(col, label, value, note=''):
    col.markdown(f'<div class="card"><div class="label">{escape(label)}</div><div class="value">{escape(value)}</div>'
                 f'<div class="note">{escape(note)}</div></div>', unsafe_allow_html=True)


def hero(title, text):
    st.markdown(f'<div class="hero"><h1>{escape(title)}</h1><p>{escape(text)}</p></div>', unsafe_allow_html=True)


def style(fig, title, height=340, legend=False):
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=INK), x=0.02), height=height,
                      paper_bgcolor='#ffffff', plot_bgcolor='#ffffff', font=dict(color=MUTED),
                      margin=dict(l=10, r=20, t=55, b=10), showlegend=legend,
                      legend=dict(orientation='h', y=-0.18), barcornerradius=4)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def show(fig, where=st):
    where.plotly_chart(fig, theme=None, config={'displayModeBar': False})


def hbar(labels, values, title, color=BLUE, height=380, fmt=',.0f', prefix='£'):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation='h', marker_color=color,
                           hovertemplate=f'%{{y}}<br>{prefix}%{{x:{fmt}}}<extra></extra>'))
    fig.update_yaxes(autorange='reversed')
    return style(fig, title, height)


summary = data('segment_summary.csv')
scores = data('repurchase_scores.csv')
future = data('forecast_future.csv').assign(Week=lambda d: pd.to_datetime(d['Week']))
ahead = future.dropna(subset=['Forecast'])
at_risk = scores[(scores['Repurchase_Probability'] < 0.30) & (scores['Monetary'] >= 500)]

st.sidebar.markdown('## 📈 Retail Intelligence')
st.sidebar.caption(f"Online Retail II\n\n{kpis['date_from']} → {kpis['date_to']}")
page = st.sidebar.radio('Page', ['Executive summary', 'Sales', 'Customers', 'Forecast', 'Retention', 'Model quality'],
                        label_visibility='collapsed')

# ------------------------------------------------------------------ Executive summary
if page == 'Executive summary':
    hero('From 1 million sales lines to clear decisions',
         'Who are our best customers? What sells? What comes next? Who are we about to lose?')
    c = st.columns(4)
    card(c[0], 'Total revenue (gross)', money(kpis['revenue']), 'before returns')
    card(c[1], 'Orders', f"{kpis['orders']:,}", f"average {money(kpis['avg_order_value'])} per order")
    card(c[2], 'Identified customers', f"{kpis['customers']:,}", f"{kpis['guest_share']:.1%} of lines are guest checkouts")
    card(c[3], 'Forecast, next 8 weeks', money(ahead['Forecast'].sum()), kpis['best_forecast_method'])

    st.subheader('What should the company do now?')
    top = summary.set_index('Segment')
    c = st.columns(3)
    actions = [
        (BLUE, 'Protect the best customers', f"{top.loc['Champions', 'Revenue_Share']:.0%}",
         f"of identified-customer revenue comes from Champions, who are {top.loc['Champions', 'Customer_Share']:.0%} of customers."),
        (ORANGE, 'Win back valuable customers', f'{len(at_risk):,}',
         f"customers spent £500+ ({money(at_risk['Monetary'].sum())} historically) and have under 30% chance to return."),
        (AQUA, 'Focus the next campaign', money(scores.nlargest(100, 'Expected_Value_90d')['Expected_Value_90d'].sum()),
         'expected spend in 90 days from the top 100 customers (two-stage model estimate).'),
    ]
    for col, (color, title, value, note) in zip(c, actions):
        col.markdown(f'<div class="card action" style="--c:{color}"><h4>{title}</h4><div class="value">{value}</div>'
                     f'<div class="note">{note}</div></div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    monthly = data('monthly_sales.csv')
    fig = go.Figure(go.Scatter(x=monthly['Month'], y=monthly['Revenue'], mode='lines', line=dict(color=BLUE, width=3),
                               fill='tozeroy', fillcolor='rgba(42,120,214,.10)',
                               hovertemplate='%{x|%b %Y}<br>£%{y:,.0f}<extra></extra>'))
    fig.update_yaxes(rangemode='tozero')
    show(style(fig, 'Monthly revenue (last month is partial)'), left)
    fig = go.Figure()
    for column, name, color in [('Customer_Share', 'Share of customers', '#b8c4d9'), ('Revenue_Share', 'Share of revenue', BLUE)]:
        fig.add_bar(x=summary['Segment'], y=summary[column], name=name, marker_color=color,
                    hovertemplate='%{x}: %{y:.0%}<extra></extra>')
    fig.update_yaxes(tickformat='.0%')
    show(style(fig, 'Few customers, much of the money', legend=True), right)

# ------------------------------------------------------------------ Sales
elif page == 'Sales':
    hero('Sales performance', 'Seasonality, best products, markets and selling days.')
    monthly = data('monthly_sales.csv')
    left, right = st.columns(2)
    for col, column, title, prefix in [(left, 'Revenue', 'Revenue by month', '£'), (right, 'Orders', 'Orders by month', '')]:
        fig = go.Figure(go.Bar(x=monthly['Month'], y=monthly[column], marker_color=BLUE,
                               hovertemplate=f'%{{x|%b %Y}}<br>{prefix}%{{y:,.0f}}<extra></extra>'))
        show(style(fig, title), col)
    products, countries = data('top_products.csv'), data('country_sales.csv')
    left, right = st.columns(2)
    top = products.head(10)
    show(hbar(top['Description'], top['Revenue'], 'Top 10 products (gross revenue)'), left)
    other = countries[countries['Country'] != 'United Kingdom'].head(10)
    show(hbar(other['Country'], other['Revenue'], 'Top 10 markets outside the UK'), right)
    uk = countries.loc[countries['Country'] == 'United Kingdom', 'Share %']
    if len(uk):
        st.info(f'The United Kingdom alone brings {uk.iloc[0]:.1f}% of revenue.')
    weekday = data('weekday_sales.csv')
    fig = go.Figure(go.Bar(x=weekday['DayOfWeek'], y=weekday['Revenue'], marker_color=BLUE,
                           hovertemplate='%{x}<br>£%{y:,.0f}<extra></extra>'))
    show(style(fig, 'Revenue by weekday'))
    with st.expander('Top 50 products table'):
        st.dataframe(products, hide_index=True, width='stretch')

# ------------------------------------------------------------------ Customers
elif page == 'Customers':
    hero('Customer segments', 'RFM (Recency, Frequency, Monetary) + K-Means. Each group gets its own plan.')
    for col, (_, r) in zip(st.columns(len(summary)), summary.iterrows()):
        col.markdown(f'<div class="card action" style="--c:{SEG_COLORS[r["Segment"]]}"><h4>{r["Segment"]}</h4>'
                     f'<div class="value">{r["Customers"]:,.0f}</div>'
                     f'<div class="note">{r["Revenue_Share"]:.0%} of revenue · last order {r["Avg_Recency"]:.0f} days ago · '
                     f'{r["Avg_Frequency"]:.1f} orders · {money(r["Avg_Monetary"])} avg spend</div>'
                     f'<p style="margin-top:10px">{escape(r["Recommended_Action"])}</p></div>', unsafe_allow_html=True)
    segments = data('segments.csv')
    fig = go.Figure()
    for name, color in SEG_COLORS.items():
        part = segments[segments['Segment'] == name]
        fig.add_scattergl(x=part['Recency'], y=part['Monetary'], mode='markers', name=name,
                          marker=dict(color=color, size=8, opacity=.5),
                          text=part['CustomerID'],
                          hovertemplate='Customer %{text}<br>%{x} days · £%{y:,.0f}<extra></extra>')
    fig.update_yaxes(type='log', title='Total spend £ (log)')
    fig.update_xaxes(title='Days since last order')
    show(style(fig, 'Customer map', 460, legend=True))
    chosen = st.selectbox('Explore a segment', summary['Segment'])
    part = segments[segments['Segment'] == chosen].sort_values('Monetary', ascending=False)
    st.dataframe(part.head(200), hide_index=True, width='stretch')
    st.download_button('Download this segment (CSV)', part.to_csv(index=False), file_name=f'segment_{chosen}.csv')
    with st.expander('Why 4 groups?'):
        quality = data('silhouette.csv')
        fig = go.Figure(go.Scatter(x=quality['k'], y=quality['silhouette'], mode='lines+markers', line=dict(color=BLUE, width=2)))
        show(style(fig, 'Silhouette score by number of groups', 280))
        st.caption('We chose k = 4 because it gives four different business actions, even if a smaller k scores higher.')

# ------------------------------------------------------------------ Forecast
elif page == 'Forecast':
    hero('8-week revenue forecast', 'Several methods compete on the last 13 weeks. The most accurate one is used.')
    backtest = data('forecast_backtest.csv')
    c = st.columns(3)
    card(c[0], 'Chosen method', kpis['best_forecast_method'])
    card(c[1], 'Typical error (MAPE)', f"{backtest.loc[0, 'MAPE_%']:.1f}%", 'on the last 13 weeks')
    card(c[2], 'Expected revenue, 8 weeks', money(ahead['Forecast'].sum()))
    recent = future.tail(60)
    fig = go.Figure()
    fig.add_scatter(x=recent['Week'], y=recent['Actual'], name='Actual', line=dict(color=BLUE, width=2))
    fig.add_scatter(x=recent['Week'], y=recent['Forecast'], name='Forecast', line=dict(color=ORANGE, width=2, dash='dash'))
    fig.update_yaxes(rangemode='tozero')
    fig.update_layout(hovermode='x unified')
    show(style(fig, 'Weekly revenue (£)', 420, legend=True))
    series = data('forecast_backtest_series.csv')
    fig = go.Figure()
    fig.add_scatter(x=series['Week'], y=series['Actual'], name='Actual', line=dict(color=BLUE, width=2))
    fig.add_scatter(x=series['Week'], y=series[kpis['best_forecast_method']], name=kpis['best_forecast_method'],
                    line=dict(color=ORANGE, width=2))
    fig.update_yaxes(rangemode='tozero')
    fig.update_layout(hovermode='x unified')
    show(style(fig, 'Back-test: what we would have predicted', legend=True))
    st.dataframe(backtest.round(2), hide_index=True, width='stretch')
    st.warning('Only two years of data: treat the forecast as a planning range, especially around Christmas.')

# ------------------------------------------------------------------ Retention
elif page == 'Retention':
    hero('Who are we about to lose?', 'Chance of buying again within 90 days, and what each customer is expected to spend.')
    c1, c2 = st.columns(2)
    threshold = c1.slider('Repurchase probability below', 0.05, 0.95, 0.30, 0.05)
    min_value = c2.number_input('Total spend at least (£)', min_value=0, value=500, step=100)
    flagged = scores[(scores['Repurchase_Probability'] < threshold) & (scores['Monetary'] >= min_value)]
    c = st.columns(3)
    card(c[0], 'Customers to win back', f'{len(flagged):,}')
    card(c[1], 'Their historical spend', money(flagged['Monetary'].sum()))
    card(c[2], 'Overdue vs their own rhythm', f"{int(flagged['Overdue'].sum()):,}", 'silent longer than usual')
    columns = ['CustomerID', 'Segment', 'Country', 'Repurchase_Probability', 'Expected_Value_90d', 'Monetary',
               'Frequency', 'Recency']
    config = {'Repurchase_Probability': st.column_config.ProgressColumn('Chance to return', min_value=0, max_value=1,
                                                                        format='percent'),
              'Expected_Value_90d': st.column_config.NumberColumn('Expected spend 90d', format='£%.0f'),
              'Monetary': st.column_config.NumberColumn('Total spend', format='£%.0f'),
              'Recency': 'Days silent', 'Frequency': 'Orders'}
    st.dataframe(flagged.sort_values('Monetary', ascending=False)[columns].head(300), column_config=config,
                 hide_index=True, width='stretch')
    st.download_button('Download win-back list (CSV)', flagged.to_csv(index=False), file_name='winback_list.csv')
    st.subheader('Look up one customer')
    cid = st.selectbox('Customer ID', scores['CustomerID'].sort_values())
    r = scores[scores['CustomerID'] == cid].iloc[0]
    c = st.columns(4)
    card(c[0], 'Segment', str(r['Segment']))
    card(c[1], 'Chance to return', f"{r['Repurchase_Probability']:.0%}")
    card(c[2], 'Expected spend, 90 days', money(r['Expected_Value_90d']))
    card(c[3], 'History', money(r['Monetary']), f"{r['Frequency']:.0f} orders · {r['Recency']:.0f} days silent")

# ------------------------------------------------------------------ Model quality
else:
    hero('Can we trust the model?', f"Tested once on {metrics['n_test']:,} customers it never saw. No data from the future was used.")
    c = st.columns(4)
    card(c[0], 'Model', metrics['model'])
    card(c[1], 'ROC-AUC', f"{metrics['roc_auc']:.3f}", '0.5 = coin flip, 1.0 = perfect')
    card(c[2], 'Accuracy', f"{metrics['accuracy']:.1%}", f"baseline {metrics['majority_baseline_accuracy']:.1%}")
    card(c[3], 'Precision / Recall', f"{metrics['precision']:.0%} / {metrics['recall']:.0%}")
    left, right = st.columns(2)
    roc = data('roc_curve.csv')
    fig = go.Figure()
    fig.add_scatter(x=roc['fpr'], y=roc['tpr'], name='Model', line=dict(color=BLUE, width=3))
    fig.add_scatter(x=[0, 1], y=[0, 1], name='Random', line=dict(color='#9aa7bd', dash='dash'))
    fig.update_xaxes(title='False positive rate')
    fig.update_yaxes(title='True positive rate')
    show(style(fig, 'ROC curve (test set)', 400, legend=True), left)
    importance = data('feature_importance.csv').head(8)
    show(hbar(importance['Feature'], importance['Importance'], 'What drives the prediction', height=400,
              fmt='.3f', prefix='AUC drop '), right)
    left, right = st.columns(2)
    (tn, fp), (fn, tp) = metrics['confusion']
    left.markdown('**Confusion matrix (test set)**')
    left.table(pd.DataFrame([[tn, fp], [fn, tp]], index=['Did not return', 'Returned'],
                            columns=['Predicted: no', 'Predicted: yes']))
    right.markdown('**Model comparison (cross-validation on training data)**')
    right.dataframe(data('model_comparison.csv').round(3), hide_index=True, width='stretch')
    st.markdown('**Two-stage model vs a simple rule (cross-validation)**')
    st.dataframe(data('two_stage_comparison.csv').round(3), hide_index=True, width='stretch')
