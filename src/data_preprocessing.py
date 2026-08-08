import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(filepath):
    """Loads the dataset and performs basic preprocessing."""
    df = pd.read_csv(filepath)
    
    # Feature selection
    features = ['Age', 'AnnualIncome', 'SpendingScore', 'PurchaseFrequency', 'AverageOrderValue', 'Recency']
    X = df[features]
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return df, X_scaled, features

if __name__ == "__main__":
    df, X_scaled, feats = load_and_preprocess_data('../data/customers.csv')
    print("Data preprocessed successfully.")
    print(f"Scaled feature shape: {X_scaled.shape}")
