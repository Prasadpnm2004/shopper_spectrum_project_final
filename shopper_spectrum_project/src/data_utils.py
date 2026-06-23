import re
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    'InvoiceNo', 'StockCode', 'Description', 'Quantity',
    'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country'
]


def load_retail_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Dataset not found: {path}')
    if path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(path)
    elif path.suffix.lower() == '.csv':
        df = pd.read_csv(path, encoding='ISO-8859-1')
    else:
        raise ValueError('Use CSV or Excel dataset only.')

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    return df


def clean_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data = data[REQUIRED_COLUMNS]
    data = data.dropna(subset=['CustomerID', 'Description'])
    data['InvoiceNo'] = data['InvoiceNo'].astype(str)
    data = data[~data['InvoiceNo'].str.startswith('C', na=False)]
    data['Quantity'] = pd.to_numeric(data['Quantity'], errors='coerce')
    data['UnitPrice'] = pd.to_numeric(data['UnitPrice'], errors='coerce')
    data = data[(data['Quantity'] > 0) & (data['UnitPrice'] > 0)]
    data['InvoiceDate'] = pd.to_datetime(data['InvoiceDate'], errors='coerce')
    data = data.dropna(subset=['InvoiceDate'])
    data = data.drop_duplicates()
    data['CustomerID'] = data['CustomerID'].astype(float).astype(int).astype(str)
    data['Description'] = data['Description'].astype(str).str.strip().str.upper()
    data['TotalAmount'] = data['Quantity'] * data['UnitPrice']
    return data


def build_rfm(data: pd.DataFrame) -> pd.DataFrame:
    latest_date = data['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm = data.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda x: (latest_date - x.max()).days),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('TotalAmount', 'sum')
    ).reset_index()
    return rfm


def create_customer_product_matrix(data: pd.DataFrame, top_n_products: int = 1200) -> pd.DataFrame:
    top_products = data.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(top_n_products).index
    filtered = data[data['Description'].isin(top_products)]
    matrix = filtered.pivot_table(
        index='CustomerID', columns='Description', values='Quantity', aggfunc='sum', fill_value=0
    )
    return matrix


def normalize_product_name(name: str) -> str:
    return re.sub(r'\s+', ' ', str(name).strip().upper())
