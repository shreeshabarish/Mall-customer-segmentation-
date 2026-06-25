MY INTERNID: CITS4700
🛍️ Mall Customer Segmentation
Unsupervised machine learning project that segments mall customers into distinct groups using K-Means Clustering, enabling targeted marketing strategies.
📊 Dataset
Source: Mall_Customers.csv
Records: 200 customers
Features: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1–100)
Missing values: None
🔧 Tech Stack
Python 3
pandas, NumPy
scikit-learn (KMeans, StandardScaler, PCA, Silhouette Score)
Matplotlib, Seaborn
🧠 Methodology
Exploratory Data Analysis (EDA) — distributions, correlations, gender breakdown
Preprocessing — StandardScaler normalization, gender encoding
Optimal k Selection — Elbow Method + Silhouette Score (k=2 to 11)
K-Means Clustering — k-means++ initialization, k=5
Evaluation — Silhouette Score, Davies-Bouldin Index
PCA Projection — 2D visualization of 3-feature space
Cluster Profiling — descriptive statistics per segment
📈 Results
Metric
Score
Optimal Clusters (k)
5
Silhouette Score
0.5547
Davies-Bouldin Index
0.5722
Inertia
65.57
Customer Segments
Cluster
Segment
Count
Avg Income
Avg Spending
0
Average Customer
81
$55k
49.5
1
High Income, High Spender 🌟
39
$87k
82.1
2
Low Income, High Spender 💳
22
$26k
79.4
3
High Income, Low Spender 💼
35
$88k
17.1
4
Low Income, Low Spender 💰
23
$26k
20.9
📁 Files
File
Description
mall_customer_segmentation.py
Main ML script
Mall_Customers.csv
Original dataset
Mall_Customers_Segmented.csv
Dataset with cluster labels
eda_plots.png
Exploratory Data Analysis
optimal_k.png
Elbow + Silhouette plots
clusters_2d.png
2D cluster scatter plots
clusters_pca.png
PCA projection
cluster_profiles.png
Cluster comparison bar charts
🚀 How to Run
Bash
Make sure Mall_Customers.csv is in the same folder.
