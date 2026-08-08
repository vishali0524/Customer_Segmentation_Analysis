import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_clusters(df, output_dir):
    """Generates and saves basic cluster visualizations."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Customer Count by Segment
    plt.figure(figsize=(10, 6))
    sns.countplot(x='SegmentName', data=df, palette='Set2')
    plt.title('Customer Count by Segment')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'customer_count_by_segment.png'))
    plt.close()

    # 2. Income vs Spending Score
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='AnnualIncome', y='SpendingScore', hue='SegmentName', data=df, palette='Set1')
    plt.title('Income vs Spending Score by Segment')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'income_vs_spending_by_segment.png'))
    plt.close()

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'outputs', 'segmented_customers.csv')
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        out_dir = os.path.join(base_dir, 'outputs', 'charts')
        plot_clusters(df, out_dir)
        print("Charts generated successfully.")
    else:
        print("Run clustering.py first to generate segmented_customers.csv")
