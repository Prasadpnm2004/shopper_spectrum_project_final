from pathlib import Path
from data_utils import load_retail_data, clean_retail_data, build_rfm, create_customer_product_matrix
from modeling import evaluate_kmeans, train_customer_segmentation, train_recommender, save_artifacts

DATA_PATH = Path('data/online_retail.csv')
if not DATA_PATH.exists():
    xlsx = Path('data/online_retail.xlsx')
    DATA_PATH = xlsx if xlsx.exists() else DATA_PATH

if __name__ == '__main__':
    df = load_retail_data(DATA_PATH)
    clean_df = clean_retail_data(df)
    rfm = build_rfm(clean_df)
    eval_df = evaluate_kmeans(rfm)
    best_k = int(eval_df.sort_values('silhouette_score', ascending=False).iloc[0]['k'])
    if best_k != 4:
        print(f'Best silhouette k={best_k}, but using k=4 for business segment labels.')
    model, scaler, labels, rfm_clustered = train_customer_segmentation(rfm, n_clusters=4)
    matrix = create_customer_product_matrix(clean_df, top_n_products=500)
    _, similarity_df = train_recommender(matrix)
    save_artifacts(model, scaler, labels, similarity_df, 'models')
    Path('outputs').mkdir(exist_ok=True)
    clean_df.to_csv('outputs/cleaned_transactions.csv', index=False)
    rfm_clustered.to_csv('outputs/rfm_customer_segments.csv', index=False)
    eval_df.to_csv('outputs/kmeans_evaluation.csv', index=False)
    print('Training completed. Artifacts saved in models/ and outputs/.')
