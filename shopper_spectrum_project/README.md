# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

This project analyzes e-commerce transaction data, segments customers using RFM analysis and KMeans clustering, and recommends similar products using item-based collaborative filtering.

## Project Modules

1. Dataset exploration and preprocessing
2. Data cleaning and feature engineering
3. Exploratory Data Analysis
4. RFM customer segmentation
5. KMeans clustering and evaluation
6. Item-based collaborative filtering recommendation system
7. Streamlit web app

## Dataset

The uploaded dataset has already been added as `data/online_retail.csv`. You can replace it later with your own file using one of these names:

- `data/online_retail.csv`
- `data/online_retail.xlsx`

Required columns:

`InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`

## Setup

```bash
pip install -r requirements.txt
```

## Train Models

```bash
python src/train.py
```

The included ZIP already contains trained model files and generated outputs. To regenerate them, run the training command again. This creates:

- `models/kmeans_model.pkl`
- `models/scaler.pkl`
- `models/cluster_labels.pkl`
- `models/product_similarity.pkl`
- `outputs/cleaned_transactions.csv`
- `outputs/rfm_customer_segments.csv`
- `outputs/kmeans_evaluation.csv`

## Run Streamlit App

```bash
streamlit run app.py
```

## Streamlit Features

### Product Recommendation
Enter a product name and get 5 similar products using cosine similarity.

### Customer Segmentation
Enter Recency, Frequency, and Monetary values to predict customer segment:

- High-Value
- Regular
- Occasional
- At-Risk

## Folder Structure

```text
shopper_spectrum_project/
├── app.py
├── requirements.txt
├── README.md
├── data/
├── models/
├── outputs/          # created after training
├── notebooks/
│   └── Shopper_Spectrum_Project.ipynb
└── src/
    ├── data_utils.py
    ├── modeling.py
    └── train.py
```

## Business Use Cases

- Targeted marketing campaigns
- Personalized product recommendation
- At-risk customer retention
- Demand pattern analysis
- Inventory and stock optimization


## Current Dataset Added

This final version uses the provided `online_retail.csv` file as the default dataset. The training pipeline was tested successfully on this CSV and generated the model artifacts required by the Streamlit app.

## Quick Windows Commands

```powershell
cd shopper_spectrum_project
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python src\train.py
streamlit run app.py
```
