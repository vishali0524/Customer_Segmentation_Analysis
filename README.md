# Customer Segmentation Based on Behavior and Demographics

## 1. Project Overview
This is an end-to-end Data Science project focusing on customer segmentation. It uses a synthetic but realistic dataset of 500 customers to perform demographic and behavioral analysis. By utilizing unsupervised machine learning (K-Means clustering), we segment the customer base into distinct groups to extract actionable business insights and recommend targeted marketing strategies.

## 2. Problem Statement
Businesses often struggle to understand their customer base as a whole. Without knowing who their high-value customers are, or which customers are at risk of churning, marketing efforts become generic and less effective. The goal is to identify distinct customer groups so the business can personalize its approach.

## 3. Objectives
- Analyze customer demographics and purchasing behavior.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Select and scale meaningful features.
- Apply K-Means clustering to group customers.
- Determine the optimal number of clusters using the Elbow Method and Silhouette Score.
- Generate business and marketing insights for each segment.
- Present findings through an interactive Streamlit dashboard.

## 4. Dataset Description
The dataset (`data/customers.csv`) contains 500 records with the following columns:
- `CustomerID`: Unique identifier for the customer.
- `Age`: Customer's age.
- `Gender`: Male or Female.
- `AnnualIncome`: Annual income in dollars.
- `SpendingScore`: A score (1-100) assigned based on customer behavior and purchasing data.
- `PurchaseFrequency`: Number of purchases made.
- `AverageOrderValue`: Average amount spent per order.
- `TotalPurchaseAmount`: Total amount spent (Frequency × AverageOrderValue).
- `Recency`: Number of days since the last purchase.
- `ProductCategory`: Most frequent product category purchased.
- `NumberOfPurchases`: (Same as PurchaseFrequency for this dataset).
- `WebsiteVisits`: Number of times the customer visited the website.
- `CustomerTenure`: Length of the customer relationship in months.

## 5. Features
- **Data Generation:** Script to create realistic synthetic data.
- **Jupyter Notebook:** Step-by-step analysis and clustering.
- **Modular Code:** Python scripts for preprocessing, clustering, and visualization.
- **Interactive Dashboard:** Streamlit app for presenting the results interactively.

## 6. Technologies Used
- **Python:** Primary programming language.
- **Pandas & NumPy:** Data manipulation and analysis.
- **Matplotlib & Seaborn:** Static data visualization.
- **Plotly:** Interactive data visualization in the dashboard.
- **Scikit-learn:** Machine learning (K-Means, PCA, StandardScaler).
- **Streamlit:** Web application framework for the dashboard.
- **Jupyter Notebook:** Interactive development environment.

## 7. Project Architecture
```
customer-segmentation/
│
├── data/
│   └── customers.csv                # Generated dataset
│
├── notebooks/
│   └── customer_segmentation.ipynb  # Core analysis notebook
│
├── src/
│   ├── data_generation.py           # Script to generate synthetic data
│   ├── data_preprocessing.py        # Data loading and scaling module
│   ├── clustering.py                # K-Means clustering module
│   ├── create_notebook.py           # Script to programmatically create the notebook
│   └── visualization.py             # Script to generate static charts
│
├── outputs/
│   ├── charts/                      # Directory for saved static charts
│   ├── segmented_customers.csv      # Output dataset with cluster labels
│   └── cluster_summary.csv          # Statistical summary of the segments
│
├── app.py                           # Streamlit Dashboard application
├── requirements.txt                 # Project dependencies
├── run_dashboard.bat                # Windows batch script to start the dashboard
└── README.md                        # Project documentation
```

## 8. Data Cleaning
- Checked for missing values and duplicates (none found in the synthetic dataset).
- Verified correct data types for all columns.
- Ensured consistent and realistic ranges (e.g., spending score between 1 and 100).

## 9. EDA (Exploratory Data Analysis)
- Analyzed the distributions of Age, Annual Income, Spending Score, etc.
- Explored relationships like Income vs. Spending Score.
- Identified potential natural groupings within the data before applying algorithms.

## 10. Feature Selection
Selected numerical, behavior-driven features for clustering:
`['Age', 'AnnualIncome', 'SpendingScore', 'PurchaseFrequency', 'AverageOrderValue', 'Recency']`
*Note: `CustomerID` was excluded because it is merely a random identifier and holds no behavioral or demographic meaning.*

## 11. Feature Scaling
Used `StandardScaler` from scikit-learn. Since features like `AnnualIncome` (e.g., $70,000) are on a much larger scale than `Age` (e.g., 30), scaling ensures that K-Means (which relies on distance) treats all features with equal importance.

## 12. K-Means Clustering
Applied the K-Means algorithm to group customers.

## 13. Elbow Method
Calculated the Inertia (sum of squared distances to the closest cluster center) for K=2 to 10. An "elbow" point (where the rate of decrease sharply slows down) indicated the optimal number of clusters.

## 14. Silhouette Score
Calculated the Silhouette Score (a measure of how similar an object is to its own cluster compared to other clusters) to confirm the optimal K found via the Elbow Method. Optimal K was found to be 4.

## 15. Cluster Analysis
Calculated the mean values for all features within each cluster to understand the core characteristics of each group.

## 16. Customer Segment Names
Based on the analysis, the 4 clusters were logically named:
1. **High-Value Customers:** High income, high spending score.
2. **Budget Customers:** Lower income, lower spending score.
3. **At-Risk / Older Customers:** High recency (haven't purchased recently), low spending.
4. **Young High-Spenders:** Younger demographic, lower income but high spending score.

## 17. Business Insights
- **High-Value Customers:** Core revenue drivers. Treat them as VIPs.
- **Budget Customers:** Deal-hunters. Focus on volume and discounts.
- **At-Risk:** High churn probability. Need win-back campaigns.
- **Young High-Spenders:** Trendsetters. Highly susceptible to social media marketing.

## 18. Dashboard
Built an interactive dashboard using Streamlit that reads the final `segmented_customers.csv`. It features KPI metrics, segment profile tables, interactive Plotly charts, product preference deep dives, and a customer search tool.

## 19. Results
Successfully categorized 500 customers into 4 distinct, actionable segments. Provided a business-ready dashboard for marketing teams to easily filter and explore the data.

## 20. How to Install
1. Clone this repository or download the project folder.
2. Ensure you have Python 3.8+ installed.
3. Open a terminal or command prompt in the project directory.
4. Run: `pip install -r requirements.txt`

## 21. How to Run Notebook
1. Open a terminal in the project directory.
2. Run: `jupyter notebook`
3. Open `notebooks/customer_segmentation.ipynb` in the browser and run the cells sequentially.

## 22. How to Run Dashboard
- **On Windows:** Double-click the `run_dashboard.bat` file.
- **Via Terminal (Any OS):** Run `streamlit run app.py`

## 23. Limitations
- The dataset used is synthetic, though designed to mimic real-world patterns.
- K-Means struggles with non-spherical clusters and outliers.
- Only numerical features were used for the core clustering algorithm.

## 24. Future Scope
- Replace the synthetic dataset with real company data.
- Incorporate categorical variables using algorithms like K-Prototypes.
- Build a predictive classification model to automatically assign new, incoming customers to an existing segment.

## 25. Conclusion
This project successfully demonstrates an end-to-end data science workflow. It takes raw customer data, extracts meaningful patterns through machine learning, and presents actionable business recommendations via an interactive dashboard.

---

# HOW TO UNDERSTAND THIS PROJECT (Beginner Learning Guide)

**1. What is customer segmentation?**
It is the process of dividing a company's customers into groups based on common characteristics (like age, income, or buying habits) so companies can market to each group effectively.

**2. What is customer behavior?**
It refers to how customers act: how often they buy, how much they spend, what they buy, and when they last bought something.

**3. What is clustering?**
Clustering is a machine learning technique that automatically groups similar data points together without being explicitly told what the groups should be.

**4. What is K-Means?**
K-Means is a popular clustering algorithm. You tell it how many groups (K) you want. It finds the "center" of these groups and assigns every customer to the nearest center.

**5. What is a centroid?**
A centroid is the center point of a cluster. Think of it as the "average" customer for that specific group.

**6. Why do we scale data?**
Income might be 50,000 while Age is 30. K-Means uses distances to group points. If we don't scale, Income will completely dominate the math just because the numbers are bigger. Scaling puts everything on a level playing field.

**7. What is the Elbow Method?**
A technique to find the best number of clusters (K). We plot the "error" (inertia) for different K values. The graph looks like an arm, and the "elbow" point is usually the best K—where adding more clusters doesn't improve things much.

**8. What is inertia?**
Inertia measures how far away the customers are from their cluster's centroid. Lower inertia means tighter, better clusters.

**9. What is Silhouette Score?**
It's a score from -1 to 1 that measures how similar a customer is to their own cluster compared to other clusters. A higher score means the clusters are well separated.

**10. What is PCA?**
Principal Component Analysis (PCA) is a technique used to reduce the number of features. We clustered using 6 features (which requires 6 dimensions), but we can only see in 2D or 3D. PCA squashes those 6 dimensions down to 2 so we can plot them on a standard graph.

**11. How were the final segments created?**
By feeding the scaled data (Age, Income, Spending, etc.) into the K-Means algorithm with K=4. The algorithm automatically grouped similar customers. We then looked at the averages of each group to give them logical names.

**12. Why are customer segments useful to businesses?**
They allow a business to personalize marketing. You wouldn't send a "Budget Deal" to a "High-Value Luxury" customer, and you wouldn't send expensive product ads to a "Budget Customer."

---

# INTERNSHIP PRESENTATION EXPLANATION

### 3-Minute Presentation Pitch:
"Hello everyone. My project is an end-to-end Customer Segmentation pipeline. The problem I addressed is that businesses often treat all customers the same, which leads to inefficient marketing. 

To solve this, I generated a realistic dataset of 500 customers including demographics like Age and Income, and behavioral metrics like Recency and Frequency. After cleaning the data and performing Exploratory Data Analysis, I selected key numerical features and scaled them using StandardScaler.

I used the K-Means clustering algorithm. To find the optimal number of groups, I used the Elbow Method and Silhouette Score, which indicated that 4 clusters were optimal.

After clustering, I analyzed the centroids and identified four distinct segments: High-Value Customers, Budget Customers, At-Risk Customers, and Young High-Spenders. 

Finally, I built an interactive Streamlit dashboard. This dashboard allows marketing teams to filter customers, view the breakdown of segments, and most importantly, read targeted business recommendations for each group. Ultimately, this project allows a business to transition from generic marketing to highly targeted, data-driven strategies."

### Q&A (Mentor Questions)

**1. Why did you choose K-Means?**
It is computationally efficient, easy to understand, and works very well for numerical tabular data when you want to partition data into distinct groups.

**2. Why did you scale the data?**
Because K-Means uses Euclidean distance. Without scaling, a feature like Annual Income (measured in tens of thousands) would completely overshadow Age or Frequency (measured in tens).

**3. How did you select K?**
I used the Elbow Method to look for the point of diminishing returns in Inertia, and validated it with the Silhouette Score, looking for the peak score.

**4. What is inertia?**
It is the sum of squared distances of samples to their closest cluster center. It measures how internally coherent clusters are.

**5. What is silhouette score?**
It measures how similar an object is to its own cluster compared to other clusters.

**6. What is a centroid?**
The geometric center of a cluster, representing the mean of all data points in that cluster.

**7. Why didn't you use CustomerID?**
CustomerID is a unique identifier, not a feature. It holds no behavioral or demographic pattern. Including it would confuse the algorithm.

**8. What does PCA do?**
It reduces the dimensionality of the dataset. I used it specifically to reduce my 6-feature dataset down to 2 principal components so I could plot the clusters on a 2D scatter plot.

**9. How are your segments useful?**
They summarize complex, multi-dimensional customer data into 4 easy-to-understand personas.

**10. How can businesses use these segments?**
To tailor marketing campaigns, personalize product recommendations, and optimize retention strategies (like win-back emails for at-risk customers).

**11. What are the limitations?**
K-Means assumes clusters are spherical and evenly sized, which isn't always true. Also, this model only uses numerical data, ignoring potential categorical insights.

**12. Why use clustering instead of classification?**
Classification requires labeled data (knowing the groups in advance). We didn't know the groups in advance, so we needed an unsupervised method like clustering to discover them.

**13. What happens if K is too small?**
Distinct groups get merged together, and you lose valuable granularity and insight.

**14. What happens if K is too large?**
You create artificial boundaries within natural groups, making the segments too small and difficult to target effectively.

**15. How would you improve this project?**
I would use a real-world dataset, experiment with algorithms like DBSCAN for non-spherical clusters, and use K-Prototypes to include categorical variables like Gender and ProductCategory in the clustering process.
