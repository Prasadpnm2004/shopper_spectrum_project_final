from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

SEGMENT_PRIORITY = ['High-Value', 'Regular', 'Occasional', 'At-Risk']


def evaluate_kmeans(rfm: pd.DataFrame, k_range=range(2, 9), sample_size: int = 2000) -> pd.DataFrame:
    x = rfm[['Recency', 'Frequency', 'Monetary']]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    # Silhouette score is expensive on large datasets, so sample for faster training.
    if len(x_scaled) > sample_size:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(x_scaled), size=sample_size, replace=False)
    else:
        sample_idx = np.arange(len(x_scaled))
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(x_scaled)
        rows.append({
            'k': k,
            'inertia': model.inertia_,
            'silhouette_score': silhouette_score(x_scaled[sample_idx], labels[sample_idx])
        })
    return pd.DataFrame(rows)


def train_customer_segmentation(rfm: pd.DataFrame, n_clusters: int = 4):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm_out = rfm.copy()
    rfm_out['Cluster'] = model.fit_predict(x_scaled)
    labels = interpret_clusters(rfm_out)
    rfm_out['Segment'] = rfm_out['Cluster'].map(labels)
    return model, scaler, labels, rfm_out


def interpret_clusters(rfm_clustered: pd.DataFrame) -> dict:
    profile = rfm_clustered.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    profile['R_rank'] = profile['Recency'].rank(ascending=True)
    profile['F_rank'] = profile['Frequency'].rank(ascending=False)
    profile['M_rank'] = profile['Monetary'].rank(ascending=False)
    profile['Score'] = profile['R_rank'] + profile['F_rank'] + profile['M_rank']

    labels = {}
    ordered = profile.sort_values('Score').index.tolist()
    for idx, cluster in enumerate(ordered):
        labels[int(cluster)] = SEGMENT_PRIORITY[min(idx, len(SEGMENT_PRIORITY)-1)]

    # Strong at-risk override: highest recency + weak frequency/monetary
    at_risk_cluster = profile.sort_values(['Recency', 'Frequency', 'Monetary'], ascending=[False, True, True]).index[0]
    labels[int(at_risk_cluster)] = 'At-Risk'

    # Reassign remaining labels uniquely where possible
    used = {labels[int(at_risk_cluster)]}
    remaining_clusters = [int(c) for c in ordered if int(c) != int(at_risk_cluster)]
    remaining_labels = [l for l in SEGMENT_PRIORITY if l not in used]
    for c, l in zip(remaining_clusters, remaining_labels):
        labels[c] = l
    return labels


def train_recommender(customer_product_matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    product_matrix = customer_product_matrix.T
    similarity = cosine_similarity(product_matrix)
    similarity_df = pd.DataFrame(similarity, index=product_matrix.index, columns=product_matrix.index)
    return product_matrix, similarity_df


def get_recommendations(product_name: str, similarity_df: pd.DataFrame, top_n: int = 5) -> list[str]:
    product_name = str(product_name).strip().upper()
    if product_name not in similarity_df.index:
        matches = [p for p in similarity_df.index if product_name in p]
        if not matches:
            return []
        product_name = matches[0]
    scores = similarity_df[product_name].sort_values(ascending=False)
    return [p for p in scores.index if p != product_name][:top_n]


def save_artifacts(model, scaler, labels, similarity_df, output_dir='models'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / 'kmeans_model.pkl')
    joblib.dump(scaler, output_dir / 'scaler.pkl')
    joblib.dump(labels, output_dir / 'cluster_labels.pkl')
    similarity_df.to_pickle(output_dir / 'product_similarity.pkl')
