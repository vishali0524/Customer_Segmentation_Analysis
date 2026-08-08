import os
import pandas as pd
from sklearn.cluster import KMeans
from data_preprocessing import load_and_preprocess_data

def perform_clustering(df, X_scaled, features, n_clusters=4):
    """Performs K-Means clustering and adds cluster labels to the dataframe."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Generate Cluster Summary
    cluster_summary = df.groupby('Cluster')[features].mean().round(2)
    cluster_summary['Customer Count'] = df['Cluster'].value_counts()
    cluster_summary['Percentage (%)'] = (df['Cluster'].value_counts() / len(df) * 100).round(2)
    
    # Assign meaningful names
    segment_map = {
        0: 'High-Value Customers',
        1: 'Budget Customers',
        2: 'At-Risk / Older Customers',
        3: 'Young High-Spenders'
    }
    df['SegmentName'] = df['Cluster'].map(segment_map)
    
    return df, cluster_summary

if __name__ == "__main__":
    # Get absolute paths to run correctly from any directory
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'customers.csv')
    
    df, X_scaled, feats = load_and_preprocess_data(data_path)
    df, cluster_summary = perform_clustering(df, X_scaled, feats, n_clusters=4)
    
    out_dir = os.path.join(base_dir, 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    
    df.to_csv(os.path.join(out_dir, 'segmented_customers.csv'), index=False)
    cluster_summary.to_csv(os.path.join(out_dir, 'cluster_summary.csv'))
    
    print("Clustering completed. Output files generated in outputs/")
