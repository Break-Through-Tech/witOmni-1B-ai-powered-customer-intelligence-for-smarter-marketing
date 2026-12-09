import streamlit as st
import pandas as pd
from xgboost import XGBClassifier

st.set_page_config(page_title='WitOmni | Customer Insights', page_icon='🛍️', layout='centered')
st.markdown('''<style>
.block-container{max-width:850px;padding-top:2rem}
.hero{background:#e5f3ec;color:#194e43;padding:28px;border-radius:22px;margin-bottom:24px}
.hero h1{color:#194e43;font-size:2rem;margin:8px 0}
.hero p{color:#42685d;margin:0}
.stButton button,.stFormSubmitButton button{background:#216b58;color:white;border-radius:12px;border:0;padding:.7rem}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><small>WitOmni · Customer Insights</small><h1>Will they shop with us again? 🛍️</h1><p>Understand your customers better and discover ways to keep them coming back.</p></div>''', unsafe_allow_html=True)

FEATURES = ['Recency', 'PurchaseFrequency', 'AverageOrderValue', 'OrdersLast90Days']

@st.cache_resource(show_spinner='Getting your customer insights ready…')
def train_model():
    raw = pd.read_csv('https://archive.ics.uci.edu/static/public/352/data.csv', encoding='latin1')
    raw = raw.drop_duplicates().dropna(subset=['CustomerID'])
    raw = raw[~raw.InvoiceNo.astype(str).str.upper().str.startswith('C')]
    raw = raw[(raw.Quantity > 0) & (raw.UnitPrice > 0)]
    raw = raw[~raw.StockCode.astype(str).isin(['POST','DOT','C2','M','m','BANK CHARGES','AMAZONFEE','CRUK','S','D'])].copy()
    raw['InvoiceDate'] = pd.to_datetime(raw.InvoiceDate)
    cutoff = raw.InvoiceDate.quantile(.7)
    past = raw[raw.InvoiceDate <= cutoff].copy()
    future = raw[raw.InvoiceDate > cutoff]
    past['TotalPrice'] = past.Quantity * past.UnitPrice
    df = past.groupby('CustomerID').agg(total_spent=('TotalPrice','sum'), PurchaseFrequency=('InvoiceNo','nunique'), LastPurchaseDate=('InvoiceDate','max'))
    df['Recency'] = (cutoff - df.LastPurchaseDate).dt.days
    df['AverageOrderValue'] = df.total_spent / df.PurchaseFrequency
    recent = past[past.InvoiceDate > cutoff - pd.Timedelta(days=90)]
    df['OrdersLast90Days'] = recent.groupby('CustomerID').InvoiceNo.nunique().reindex(df.index, fill_value=0)
    df['target'] = df.index.isin(future.CustomerID).astype(int)
    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=.01, random_state=42, eval_metric='logloss', n_jobs=2)
    model.fit(df[FEATURES], df.target)
    return model

try:
    model = train_model()
except Exception:
    st.error('Customer insights are temporarily unavailable. Please check your internet connection and try again.')
    st.stop()

st.subheader('Tell us about your customer')
with st.form('customer'):
    a,b = st.columns(2)
    with a:
        recency = st.number_input('When did they last shop? (days ago)', 0, 350, 30)
        frequency = st.number_input('Total past orders', 1, 500, 4)
    with b:
        avg = st.number_input('Average spend per order (£)', min_value=.01, value=112.50, step=10.0)
        recent = st.number_input('Orders in the last 90 days', 0, 500, 2)
    submit = st.form_submit_button('✨ Discover customer insights', use_container_width=True)

if submit:
    if recent > frequency or (recency >= 90 and recent > 0) or (recency < 89 and recent == 0):
        st.warning('Please check the recent order count against the total orders and last purchase date.')
        st.stop()
    customer = pd.DataFrame([[recency, frequency, avg, recent]], columns=FEATURES)
    p = float(model.predict_proba(customer)[0,1])
    st.divider()
    st.subheader('Your customer at a glance')
    st.metric('Estimated chance of returning', f'{p:.0%}')
    st.progress(p)
    if p >= .75:
        st.success('💚 Looking promising! This customer is likely to shop with you again.')
        tips = [('🎁 Make them feel appreciated','Reward their loyalty with exclusive perks.'),('✨ Make it personal','Recommend products based on past purchases.'),('💌 Keep the relationship going','Offer early access to new collections.')]
    elif p >= .5:
        st.success('🌱 A promising relationship! Keep this customer engaged.')
        tips = [('✨ Recommend something they may love','Share relevant products based on past purchases.'),('💌 Stay in touch','Send a friendly, timely reminder.'),('🎁 Encourage another visit','Test a small loyalty perk.')]
    elif p >= .25:
        st.warning('💛 A little encouragement could help bring this customer back.')
        tips = [('💌 Send a friendly reminder','Share a thoughtful we-miss-you message.'),('🎁 Give them a reason to return','Test a personalized offer or free shipping.'),('💬 Listen to their needs','Ask what could improve their experience.')]
    else:
        st.warning('🧡 Let’s win them back! This customer has a low estimated return likelihood.')
        tips = [('💌 Try a win-back campaign','Reach out with a personalized message.'),('🎁 Test a special offer','Consider an incentive if the expected benefit covers its cost.'),('💬 Ask for feedback','Find out why they may have stopped shopping.')]
    st.subheader('What should we do next?')
    for title, description in tips:
        with st.container(border=True):
            st.markdown(f'**{title}**')
            st.write(description)
    st.caption('An estimate, not a guarantee. Suggested actions are ideas to test, not proven effects.')

with st.expander('About these insights'):
    st.write('This demonstration uses historical UCI Online Retail purchases from 2010–2011. The model estimates whether customers bought again during the remaining observation period after the training snapshot. It is retrained using four inputs rather than the original nine. Scores are not calibrated or validated for current customers. Recommendation bands are illustrative business rules, not optimized campaign thresholds.')


