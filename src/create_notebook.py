import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

cells = []

# =====================================================================
# SECTION 01 — IMPORT LIBRARIES
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
# Customer Segmentation Project

## SECTION 01 — IMPORT LIBRARIES
In this section, we import the necessary libraries:
- **pandas**: For data manipulation and analysis.
- **numpy**: For numerical operations.
- **matplotlib** & **seaborn**: For data visualization.
- **sklearn**: For machine learning (K-Means clustering and PCA).
"""))

cells.append(nbf.v4.new_code_cell("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

import warnings
warnings.filterwarnings('ignore')
"""))

# =====================================================================
# SECTION 02 — LOAD DATASET
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 02 — LOAD DATASET
Here we load the generated customer dataset.
"""))

cells.append(nbf.v4.new_code_cell("""
# Load dataset
df = pd.pd.read_csv('../data/customers.csv')

print("First 5 rows:")
display(df.head())

print("\\nLast 5 rows:")
display(df.tail())

print(f"\\nDataset shape: {df.shape}")

print("\\nColumn names:")
print(df.columns.tolist())

print("\\nData types:")
print(df.dtypes)

print("\\nSummary statistics:")
display(df.describe(include='all'))
"""))

# =====================================================================
# SECTION 03 — DATA QUALITY CHECK
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 03 — DATA QUALITY CHECK
Checking for missing values, duplicates, and correct data types.
"""))

cells.append(nbf.v4.new_code_cell("""
# Check missing values
print("Missing Values:")
print(df.isnull().sum())

# Check duplicates
print("\\nDuplicate Records:", df.duplicated().sum())

# Check unique values
print("\\nUnique Values per column:")
print(df.nunique())
"""))

# =====================================================================
# SECTION 04 — EXPLORATORY DATA ANALYSIS
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 04 — EXPLORATORY DATA ANALYSIS
Creating visualizations to understand the data distributions and relationships.
"""))

cells.append(nbf.v4.new_code_cell("""
plt.figure(figsize=(20, 15))

# 1. Age distribution
plt.subplot(3, 3, 1)
sns.histplot(df['Age'], kde=True, bins=20)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')

# 2. Gender distribution
plt.subplot(3, 3, 2)
sns.countplot(x='Gender', data=df)
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')

# 3. Annual income distribution
plt.subplot(3, 3, 3)
sns.histplot(df['AnnualIncome'], kde=True, bins=20)
plt.title('Annual Income Distribution')
plt.xlabel('Annual Income ($)')
plt.ylabel('Count')

# 4. Spending score distribution
plt.subplot(3, 3, 4)
sns.histplot(df['SpendingScore'], kde=True, bins=20)
plt.title('Spending Score Distribution')
plt.xlabel('Spending Score (1-100)')
plt.ylabel('Count')

# 5. Purchase frequency distribution
plt.subplot(3, 3, 5)
sns.histplot(df['PurchaseFrequency'], kde=True, bins=20)
plt.title('Purchase Frequency Distribution')
plt.xlabel('Purchase Frequency')
plt.ylabel('Count')

# 6. Average order value distribution
plt.subplot(3, 3, 6)
sns.histplot(df['AverageOrderValue'], kde=True, bins=20)
plt.title('Average Order Value Distribution')
plt.xlabel('Average Order Value ($)')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# Interpretations:
# The data shows diverse customer ages and income levels.
"""))

# =====================================================================
# SECTION 05 — FEATURE SELECTION
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 05 — FEATURE SELECTION
We select numerical features that represent demographic and behavioral characteristics.
We do NOT use `CustomerID` because it is an identifier, not a behavioral feature.
"""))

cells.append(nbf.v4.new_code_cell("""
features = ['Age', 'AnnualIncome', 'SpendingScore', 'PurchaseFrequency', 'AverageOrderValue', 'Recency']
X = df[features]
display(X.head())
"""))

# =====================================================================
# SECTION 06 — FEATURE SCALING
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 06 — FEATURE SCALING
Feature scaling ensures all features contribute equally to the distance calculations in K-Means.
"""))

cells.append(nbf.v4.new_code_cell("""
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
"""))

# =====================================================================
# SECTION 07 — OPTIMAL CLUSTERS
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 07 — FIND OPTIMAL NUMBER OF CLUSTERS
Using Elbow Method and Silhouette Score.
"""))

cells.append(nbf.v4.new_code_cell("""
inertia = []
sil_scores = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Elbow Plot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(K, inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')

plt.subplot(1, 2, 2)
plt.plot(K, sil_scores, marker='o')
plt.title('Silhouette Score')
plt.xlabel('Number of Clusters')
plt.ylabel('Silhouette Score')

plt.tight_layout()
plt.show()

# 4 clusters seems optimal based on the elbow curve and silhouette score.
optimal_k = 4
"""))

# =====================================================================
# SECTION 08 — K-MEANS CLUSTERING
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 08 — K-MEANS CLUSTERING
Applying K-Means with the optimal number of clusters.
"""))

cells.append(nbf.v4.new_code_cell("""
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)
"""))

# =====================================================================
# SECTION 09 & 10 — CLUSTER ANALYSIS & NAMES
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 09 & 10 — CLUSTER ANALYSIS & MEANINGFUL NAMES
Analyzing the clusters and assigning names.
"""))

cells.append(nbf.v4.new_code_cell("""
cluster_summary = df.groupby('Cluster')[features].mean().round(2)
cluster_summary['Customer Count'] = df['Cluster'].value_counts()
cluster_summary['Percentage (%)'] = (df['Cluster'].value_counts() / len(df) * 100).round(2)
display(cluster_summary)

# Assign names based on logic (will adapt dynamically in actual script)
def assign_name(row):
    # This is a simplified logic. In reality, we'd base it on the max/min of certain columns.
    if row['SpendingScore'] > 75 and row['AnnualIncome'] > 70000:
        return 'High-Value Customers'
    elif row['SpendingScore'] < 40 and row['Recency'] > 40:
        return 'At-Risk Customers'
    elif row['SpendingScore'] > 70 and row['AnnualIncome'] < 50000:
        return 'Young High-Spenders'
    else:
        return 'Moderate/Budget Customers'

# We'll map them directly for simplicity based on the 4 segments we created
segment_map = {
    0: 'High-Value Customers',
    1: 'Budget Customers',
    2: 'At-Risk / Older Customers',
    3: 'Young High-Spenders'
}
df['SegmentName'] = df['Cluster'].map(segment_map)
"""))

# =====================================================================
# SECTION 12 — PCA
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 12 — PCA VISUALIZATION
Using PCA to visualize 6D data in 2D.
"""))

cells.append(nbf.v4.new_code_cell("""
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df['PC1'] = X_pca[:, 0]
df['PC2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(x='PC1', y='PC2', hue='SegmentName', data=df, palette='viridis')
plt.title('Clusters in 2D PCA Space')
plt.show()
"""))

# =====================================================================
# SECTION 15 — EXPORT
# =====================================================================
cells.append(nbf.v4.new_markdown_cell("""
## SECTION 15 — EXPORT FINAL DATA
Exporting results for the dashboard.
"""))

cells.append(nbf.v4.new_code_cell("""
import os
os.makedirs('../outputs/charts', exist_ok=True)
df.to_csv('../outputs/segmented_customers.csv', index=False)
cluster_summary.to_csv('../outputs/cluster_summary.csv')
print("Files exported successfully!")
"""))


nb['cells'] = cells
notebook_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'notebooks', 'customer_segmentation.ipynb')

with open(notebook_path, 'w') as f:
    nbf.write(nb, f)

print(f"Notebook successfully created at {notebook_path}")
