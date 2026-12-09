"""Retail Intelligence dashboard.   Run:  python run_all.py   then:  streamlit run app.py"""
import base64
import json
import math
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parent / 'outputs'
INK, MUTED, GRID = '#eef2ff', '#a7b2d8', 'rgba(150,165,255,.13)'
BLUE, AQUA, ORANGE, VIOLET, CYAN = '#1e8fe1', '#0ea58f', '#d97f0e', '#8b5cf6', '#22d3ee'
SEG_COLORS = {'Champions': VIOLET, 'Loyal': AQUA, 'At Risk': ORANGE, 'Hibernating': '#d6568c'}

st.set_page_config(page_title='Retail Intelligence', page_icon='📈', layout='wide')
WAVE = ''.join(f'<circle cx="{x}" cy="{60 + 34 * math.sin(x / 55 + k / 3) + k * 7:.1f}" r="1.1" fill="#4f8cff" opacity="{.15 + k * .07:.2f}"/>'
               for k in range(9) for x in range(0, 620, 9))


def uri(body, w, h):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">{body}</svg>'
    return 'data:image/svg+xml;base64,' + base64.b64encode(svg.encode()).decode()


st.markdown("""<style>
[data-testid="stAppViewContainer"] {background: radial-gradient(1000px 500px at 85% -10%, #1b2268 0%, transparent 60%), #080d26;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3.4rem; max-width: 1320px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#0c1236 0%,#0a0f2e 60%,#1a1250 100%); border-right:1px solid rgba(130,140,255,.18);}
[data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stRadio) {width:100% !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:6px; width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] > div {width:100%;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {width:100%; padding:11px 14px; border-radius:12px; margin:0; border:1px solid transparent;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {display:none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background:rgba(124,92,255,.16);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background:linear-gradient(90deg,#5b3df0,#2f2a9e); border-color:#8b7bff; box-shadow:0 0 18px rgba(124,92,255,.45);}
.brand {text-align:center; margin-bottom:14px;}
.brand b {display:block; font-size:1.75rem; color:#fff; letter-spacing:1px;}
.brand b span {color:#22d3ee;}
.brand small {color:#a7b2d8; letter-spacing:2.5px; font-size:.66rem;}
.hero {border-left:5px solid #8b5cf6; padding:4px 0 4px 18px; margin-bottom:18px; background-repeat:no-repeat; background-position:right center;}
.hero h1 {color:#fff; font-size:2rem; margin:0; padding:0;}
.hero p {color:#a7b2d8; margin:2px 0 0 0;}
.card {border:1px solid rgba(130,140,255,.25); border-radius:16px; padding:16px 18px; margin-bottom:14px; min-height:128px;
       background:linear-gradient(145deg,#182255 0%,#10173a 100%); box-shadow:0 8px 26px rgba(0,0,0,.35); display:flex; gap:12px; align-items:flex-start;}
.card .body {flex:1; min-width:0;}
.card .label {color:#c4ccee; font-size:.85rem;}
.card .value {color:#fff; font-size:1.7rem; font-weight:700; line-height:1.35;}
.card .note {color:#a7b2d8; font-size:.8rem;}
.icon {width:44px; height:44px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1.3rem; flex:none;}
.spark {width:100%; height:26px; margin-top:4px;}
.ring {width:76px; height:76px; border-radius:50%; flex:none; display:flex; align-items:center; justify-content:center; align-self:center;}
.ring i {width:58px; height:58px; border-radius:50%; background:#121a40; display:flex; align-items:center; justify-content:center; font-style:normal; font-weight:700; color:#fff;}
.action {min-height:200px; display:block; border-top:3px solid var(--c);}
.action h4 {margin:0 0 4px 0; padding:0; font-size:1.02rem; color:#fff;}
[class*="st-key-panel"] {background:linear-gradient(160deg,#121b45,#0e1536); border-radius:16px; border-color:rgba(130,140,255,.25);}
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


def spark(values, color):
    v = [float(x) for x in values]
    low, span = min(v), (max(v) - min(v)) or 1
    points = ' '.join(f'{i * 200 / (len(v) - 1):.1f},{28 - (x - low) / span * 24:.1f}' for i, x in enumerate(v))
    return uri(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>', 200, 30)


def card(col, label, value, note='', icon='', color=VIOLET, trend=None):
    badge = f'<div class="icon" style="background:{color}33;box-shadow:0 0 16px {color}66">{icon}</div>' if icon else ''
    line = f'<img class="spark" src="{spark(trend, color)}">' if trend is not None and len(trend) > 1 else ''
    col.markdown(f'<div class="card">{badge}<div class="body"><div class="label">{escape(label)}</div>'
                 f'<div class="value">{escape(value)}</div><div class="note">{escape(note)}</div>{line}</div></div>',
                 unsafe_allow_html=True)


def hero(title, text):
    art = uri(WAVE, 620, 140)
    st.markdown(f'<div class="hero" style="background-image:url({art})"><h1>{escape(title)}</h1><p>{escape(text)}</p></div>',
                unsafe_allow_html=True)


def style(fig, title, height=340, legend=False):
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=INK), x=0.02), height=height,
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color=MUTED),
                      hoverlabel=dict(bgcolor='#1b255c', font=dict(color='#fff')),
                      margin=dict(l=10, r=20, t=55, b=10), showlegend=legend,
                      legend=dict(orientation='h', y=-0.18), barcornerradius=6)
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

LOGO = '<path d="M14 28h52l-6 44H20z" fill="none" stroke="#22d3ee" stroke-width="5" stroke-linejoin="round"/><path d="M28 28c0-24 24-24 24 0" fill="none" stroke="#8b5cf6" stroke-width="5"/><path d="M28 60l9-10 8 6 13-17" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
st.sidebar.markdown(f'<div class="brand"><img src="{uri(LOGO, 80, 80)}" width="74"><b>RETAIL<span>IQ</span></b>'
                    '<small>INTELLIGENT COMMERCE</small></div>', unsafe_allow_html=True)
PAGES = {'Overview': '🏠', 'Sales': '📊', 'Customers': '👥', 'Forecast': '📈', 'Retention': '🛡️', 'Model Lab': '🧪'}
page = st.sidebar.radio('Page', list(PAGES), format_func=lambda p: f'{PAGES[p]}  {p}', label_visibility='collapsed')
st.sidebar.caption(f"Online Retail II · {kpis['date_from']} → {kpis['date_to']}")

# ------------------------------------------------------------------ Executive summary
if page == 'Overview':
    hero('Retail Intelligence Overview', 'Turn retail data into confident decisions.')
    monthly = data('monthly_sales.csv')
    full = monthly.iloc[:-1]                       # last month is partial
    c = st.columns(4)
    card(c[0], 'Gross revenue', money(kpis['revenue']), 'before returns', '💰', BLUE, full['Revenue'].tail(12))
    card(c[1], 'Orders', f"{kpis['orders']:,}", f"average {money(kpis['avg_order_value'])} per order", '📦', VIOLET,
         full['Orders'].tail(12))
    card(c[2], 'Identified customers', f"{kpis['customers']:,}",
         f"{kpis['guest_share']:.1%} of lines are guest checkouts", '👥', AQUA)
    card(c[3], '8-week forecast', money(ahead['Forecast'].sum()), kpis['best_forecast_method'], '🗓️', ORANGE,
         ahead['Forecast'])

    by_segment = summary.set_index('Segment')
    share = by_segment.loc['Champions', 'Revenue_Share']
    c = st.columns(3)
    c[0].markdown(f'<div class="card"><div class="icon" style="background:#f5b30133">🏆</div><div class="body">'
                  f'<div class="label">Champions drive</div><div class="value">{share:.0%}</div>'
                  f'<div class="note">of identified-customer revenue</div></div>'
                  f'<div class="ring" style="background:conic-gradient({CYAN} {share:.1%},#26306b 0)"><i>{share:.0%}</i></div></div>',
                  unsafe_allow_html=True)
    card(c[1], 'Valuable customers at risk', f'{len(at_risk):,}',
         f"spent £500+ ({money(at_risk['Monetary'].sum())}), under 30% chance to return", '⚠️', VIOLET)
    card(c[2], 'Top 100 customers expect', money(scores.nlargest(100, 'Expected_Value_90d')['Expected_Value_90d'].sum()),
         'model estimate for the next 90 days', '💎', AQUA)

    left, right = st.columns([3, 2])
    with left.container(border=True, key='panel_trend'):
        period = st.radio('Period', ['All time', 'Last 12 months'], horizontal=True, label_visibility='collapsed')
        shown = monthly if period == 'All time' else monthly.tail(12)
        fig = go.Figure(go.Scatter(x=shown['Month'], y=shown['Revenue'], mode='lines+markers',
                                   line=dict(color=CYAN, width=3, shape='spline', smoothing=.5), marker=dict(size=8),
                                   fill='tozeroy', fillcolor='rgba(34,150,238,.18)',
                                   hovertemplate='%{x|%b %Y}<br>£%{y:,.0f}<extra></extra>'))
        fig.update_yaxes(rangemode='tozero')
        show(style(fig, 'Monthly revenue trend (last month partial)', 330))
    with right.container(border=True, key='panel_segments'):
        fig = go.Figure(go.Pie(labels=summary['Segment'], values=summary['Customers'], hole=.66, sort=False,
                               marker=dict(colors=[SEG_COLORS[x] for x in summary['Segment']],
                                           line=dict(color='#10183d', width=2)),
                               textinfo='percent', textposition='inside',
                               hovertemplate='%{label}: %{value:,} customers<extra></extra>'))
        fig.add_annotation(text=f"<b>{summary['Customers'].sum():,}</b><br>customers", showarrow=False,
                           font=dict(color=INK, size=18))
        show(style(fig, 'Customer segments', 384, legend=True))

    left, right = st.columns([3, 2])
    with left.container(border=True, key='panel_days'):
        weekday = data('weekday_sales.csv')
        fig = go.Figure(go.Bar(x=weekday['DayOfWeek'].str[:3], y=weekday['Revenue'],
                               marker=dict(color=weekday['Revenue'], colorscale=[[0, '#5b3df0'], [1, CYAN]]),
                               hovertemplate='%{x}<br>£%{y:,.0f}<extra></extra>'))
        show(style(fig, 'Sales performance by weekday', 300))
    with right.container(border=True, key='panel_model'):
        fig = go.Figure(go.Indicator(mode='gauge+number', value=metrics['roc_auc'], number=dict(valueformat='.3f'),
                                     gauge=dict(axis=dict(range=[0.5, 1]), bar=dict(color=CYAN),
                                                bgcolor='#1b255c', borderwidth=0)))
        show(style(fig, f"Model quality · {metrics['model']} · ROC-AUC", 205))
        a, b = st.columns(2)
        a.metric('Accuracy', f"{metrics['accuracy']:.1%}")
        b.metric('Baseline', f"{metrics['majority_baseline_accuracy']:.1%}")

    st.subheader('Find a customer or a product')
    query = st.text_input('Search', placeholder='Customer ID (e.g. 12346) or part of a product name',
                          label_visibility='collapsed').strip()
    if query.isdigit():
        found = scores[scores['CustomerID'].astype(str) == query]
        if len(found):
            st.dataframe(found, hide_index=True, width='stretch')
        else:
            st.info('No customer with this ID.')
    elif query:
        products = data('top_products.csv')
        found = products[products['Description'].str.contains(query, case=False, regex=False)]
        if len(found):
            st.dataframe(found, hide_index=True, width='stretch')
        else:
            st.info('Not found among the top 50 products.')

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
