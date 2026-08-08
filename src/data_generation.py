import pandas as pd
import numpy as np
import random
import os

# Set seeds for reproducibility
np.random.seed(42)
random.seed(42)

n_customers = 500

# Generating base features
customer_ids = [f'CUST{str(i).zfill(4)}' for i in range(1, n_customers + 1)]
ages = np.random.randint(18, 70, size=n_customers)
genders = np.random.choice(['Male', 'Female'], size=n_customers, p=[0.48, 0.52])

# Let's create some underlying "segments" to make the data realistic for clustering
annual_incomes = []
spending_scores = []
purchase_frequencies = []
average_order_values = []
recencies = []
customer_tenures = []

for age in ages:
    rand_val = random.random()
    if age < 30 and rand_val < 0.6:
        # Segment 1: Young, Low-ish Income, High Spending
        income = np.random.normal(35000, 10000)
        score = np.random.normal(80, 10)
        freq = np.random.normal(30, 5)
        aov = np.random.normal(50, 15)
        rec = np.random.normal(15, 5)
        tenure = np.random.normal(12, 6)
    elif age >= 30 and age < 50 and rand_val < 0.5:
        # Segment 2: Middle-aged, High Income, High Spending (High Value)
        income = np.random.normal(90000, 20000)
        score = np.random.normal(85, 10)
        freq = np.random.normal(40, 10)
        aov = np.random.normal(150, 30)
        rec = np.random.normal(10, 4)
        tenure = np.random.normal(48, 12)
    elif age >= 50 and rand_val < 0.6:
        # Segment 3: Older, Moderate Income, Low Spending
        income = np.random.normal(70000, 15000)
        score = np.random.normal(30, 10)
        freq = np.random.normal(10, 3)
        aov = np.random.normal(60, 20)
        rec = np.random.normal(60, 15)
        tenure = np.random.normal(60, 20)
    else:
        # Segment 4: Any age, Budget/Low Spending
        income = np.random.normal(45000, 15000)
        score = np.random.normal(40, 15)
        freq = np.random.normal(15, 5)
        aov = np.random.normal(40, 15)
        rec = np.random.normal(40, 15)
        tenure = np.random.normal(24, 12)
        
    annual_incomes.append(max(15000, int(income)))
    spending_scores.append(max(1, min(100, int(score))))
    purchase_frequencies.append(max(1, int(freq)))
    average_order_values.append(max(10, round(aov, 2)))
    recencies.append(max(1, int(rec)))
    customer_tenures.append(max(1, int(tenure)))

# Derived features to keep internal consistency
number_of_purchases = purchase_frequencies 
total_purchase_amount = [round(freq * aov, 2) for freq, aov in zip(number_of_purchases, average_order_values)]
website_visits = [max(1, int(freq * np.random.uniform(1.1, 2.5))) for freq in purchase_frequencies]

product_categories = np.random.choice(
    ['Electronics', 'Apparel', 'Home & Garden', 'Beauty', 'Sports'], 
    size=n_customers,
    p=[0.25, 0.3, 0.2, 0.15, 0.1]
)

df = pd.DataFrame({
    'CustomerID': customer_ids,
    'Age': ages,
    'Gender': genders,
    'AnnualIncome': annual_incomes,
    'SpendingScore': spending_scores,
    'PurchaseFrequency': purchase_frequencies,
    'AverageOrderValue': average_order_values,
    'TotalPurchaseAmount': total_purchase_amount,
    'Recency': recencies,
    'ProductCategory': product_categories,
    'NumberOfPurchases': number_of_purchases,
    'WebsiteVisits': website_visits,
    'CustomerTenure': customer_tenures
})

# Save to data/customers.csv
output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'customers.csv')
df.to_csv(output_path, index=False)
print(f"Dataset successfully generated and saved to {output_path}")
print(f"Shape: {df.shape}")
