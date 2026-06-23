import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title='Shopper Spectrum', page_icon='🛒', layout='wide')

MODEL_DIR = Path('models')

@st.cache_resource
def load_artifacts():
    required = ['kmeans_model.pkl', 'scaler.pkl', 'cluster_labels.pkl', 'product_similarity.pkl']
    missing = [f for f in required if not (MODEL_DIR / f).exists()]
    if missing:
        return None, missing
    model = joblib.load(MODEL_DIR / 'kmeans_model.pkl')
    scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
    labels = joblib.load(MODEL_DIR / 'cluster_labels.pkl')
    similarity_df = pd.read_pickle(MODEL_DIR / 'product_similarity.pkl')
    return (model, scaler, labels, similarity_df), []

st.markdown('''
<style>
.main-title {font-size: 42px; font-weight: 800; color: #1f2937;}
.sub-text {font-size: 18px; color: #4b5563;}
.card {padding: 18px; border-radius: 16px; background-color: #f8fafc; border: 1px solid #e5e7eb; margin-bottom: 10px;}
.metric-card {padding: 20px; border-radius: 14px; background: linear-gradient(135deg,#eef2ff,#f8fafc); border: 1px solid #dbeafe;}
.result {font-size: 25px; font-weight: 700; color: #2563eb;}
</style>
''', unsafe_allow_html=True)

st.markdown('<div class="main-title">🛒 Shopper Spectrum</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Customer Segmentation and Product Recommendations in E-Commerce</div>', unsafe_allow_html=True)
st.divider()

artifacts, missing = load_artifacts()
if missing:
    st.error('Model files are missing. First place your dataset in data/online_retail.csv or data/online_retail.xlsx and run: python src/train.py')
    st.stop()

model, scaler, labels, similarity_df = artifacts

module = st.sidebar.radio('Choose Module', ['Product Recommendation', 'Customer Segmentation', 'About Project'])

if module == 'Product Recommendation':
    st.header('🎯 Product Recommendation Module')
    st.write('Enter a product name and get 5 similar products using item-based collaborative filtering.')

    sample_products = list(similarity_df.index[:50])
    col1, col2 = st.columns([2, 1])
    with col1:
        product_name = st.text_input('Enter Product Name', placeholder='Example: WHITE HANGING HEART T-LIGHT HOLDER')
    with col2:
        st.write('')
        st.write('')
        show_samples = st.checkbox('Show sample product names')

    if show_samples:
        st.info(', '.join(sample_products[:15]))

    if st.button('Get Recommendations', type='primary'):
        query = product_name.strip().upper()
        if not query:
            st.warning('Please enter a product name.')
        else:
            selected = None
            if query in similarity_df.index:
                selected = query
            else:
                matches = [p for p in similarity_df.index if query in p]
                if matches:
                    selected = matches[0]

            if selected is None:
                st.error('Product not found. Try using a shorter keyword or check sample product names.')
            else:
                scores = similarity_df[selected].sort_values(ascending=False)
                recommendations = [p for p in scores.index if p != selected][:5]
                st.success(f'Recommendations based on: {selected}')
                for i, item in enumerate(recommendations, start=1):
                    st.markdown(f'<div class="card"><b>{i}. {item}</b></div>', unsafe_allow_html=True)

elif module == 'Customer Segmentation':
    st.header('🔍 Customer Segmentation Module')
    st.write('Enter RFM values to predict the customer segment.')

    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input('Recency in days', min_value=0, value=30, step=1)
    with col2:
        frequency = st.number_input('Frequency / purchases', min_value=1, value=5, step=1)
    with col3:
        monetary = st.number_input('Monetary / total spend', min_value=0.0, value=500.0, step=10.0)

    if st.button('Predict Cluster', type='primary'):
        input_df = pd.DataFrame([[recency, frequency, monetary]], columns=['Recency', 'Frequency', 'Monetary'])
        scaled = scaler.transform(input_df)
        cluster = int(model.predict(scaled)[0])
        segment = labels.get(cluster, f'Cluster {cluster}')
        st.markdown(f'<div class="metric-card">Predicted Segment<br><span class="result">{segment}</span><br>Cluster ID: {cluster}</div>', unsafe_allow_html=True)

        if segment == 'High-Value':
            st.info('Business Action: Give loyalty benefits, early access offers, and premium recommendations.')
        elif segment == 'Regular':
            st.info('Business Action: Use cross-selling and periodic discount campaigns.')
        elif segment == 'Occasional':
            st.info('Business Action: Send personalized offers to increase repeat purchases.')
        elif segment == 'At-Risk':
            st.warning('Business Action: Run win-back campaigns, coupons, and re-engagement emails.')

else:
    st.header('📌 About Project')
    st.write('This project uses RFM analysis, KMeans clustering, and item-based collaborative filtering.')
    st.markdown('''
    **Modules included:**
    - Data cleaning and preprocessing
    - Exploratory data analysis
    - RFM customer segmentation
    - KMeans clustering with evaluation
    - Product recommendation using cosine similarity
    - Streamlit web application
    ''')
