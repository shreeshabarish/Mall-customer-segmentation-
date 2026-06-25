# =============================================================================
# Mall Customer Segmentation using K-Means Clustering
# =============================================================================
# Dataset: Mall_Customers.csv
# Features: Age, Annual Income (k$), Spending Score (1-100)
# Goal: Segment customers into meaningful groups for targeted marketing
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Plot style
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_theme(style="whitegrid", palette="Set2")

# =============================================================================
# 1. LOAD & EXPLORE DATA
# =============================================================================
print("=" * 60)
print("1. LOADING & EXPLORING DATA")
print("=" * 60)

df = pd.read_csv("Mall_Customers.csv")
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nBasic statistics:\n{df.describe()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nGender distribution:\n{df['Gender'].value_counts()}")

# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Mall Customers — Exploratory Data Analysis", fontsize=16, fontweight='bold', y=1.01)

# 2a. Age distribution
axes[0, 0].hist(df['Age'], bins=20, color='steelblue', edgecolor='white', alpha=0.85)
axes[0, 0].set_title('Age Distribution')
axes[0, 0].set_xlabel('Age')
axes[0, 0].set_ylabel('Count')

# 2b. Annual Income distribution
axes[0, 1].hist(df['Annual Income (k$)'], bins=20, color='darkorange', edgecolor='white', alpha=0.85)
axes[0, 1].set_title('Annual Income Distribution (k$)')
axes[0, 1].set_xlabel('Annual Income (k$)')
axes[0, 1].set_ylabel('Count')

# 2c. Spending Score distribution
axes[0, 2].hist(df['Spending Score (1-100)'], bins=20, color='mediumseagreen', edgecolor='white', alpha=0.85)
axes[0, 2].set_title('Spending Score Distribution')
axes[0, 2].set_xlabel('Spending Score (1-100)')
axes[0, 2].set_ylabel('Count')

# 2d. Gender count
gender_counts = df['Gender'].value_counts()
axes[1, 0].bar(gender_counts.index, gender_counts.values, color=['cornflowerblue', 'salmon'], edgecolor='white')
axes[1, 0].set_title('Gender Distribution')
axes[1, 0].set_xlabel('Gender')
axes[1, 0].set_ylabel('Count')
for i, v in enumerate(gender_counts.values):
    axes[1, 0].text(i, v + 1, str(v), ha='center', fontweight='bold')

# 2e. Income vs Spending Score scatter
scatter = axes[1, 1].scatter(
    df['Annual Income (k$)'], df['Spending Score (1-100)'],
    c=df['Age'], cmap='viridis', alpha=0.7, edgecolors='white', linewidths=0.4, s=60
)
plt.colorbar(scatter, ax=axes[1, 1], label='Age')
axes[1, 1].set_title('Income vs Spending Score (coloured by Age)')
axes[1, 1].set_xlabel('Annual Income (k$)')
axes[1, 1].set_ylabel('Spending Score (1-100)')

# 2f. Correlation heatmap
corr = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=axes[1, 2],
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
axes[1, 2].set_title('Correlation Heatmap')

plt.tight_layout()
plt.savefig("eda_plots.png", bbox_inches='tight')
plt.show()
print("EDA plots saved → eda_plots.png")

# =============================================================================
# 3. FEATURE ENGINEERING & PREPROCESSING
# =============================================================================
print("\n" + "=" * 60)
print("3. FEATURE ENGINEERING & PREPROCESSING")
print("=" * 60)

# Encode Gender
df['Gender_Encoded'] = (df['Gender'] == 'Female').astype(int)

# Features for clustering (Income + Spending Score is the classic combo; we also try all features)
features_2d  = ['Annual Income (k$)', 'Spending Score (1-100)']
features_all = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']

scaler    = StandardScaler()
scaler_all = StandardScaler()
X_2d  = scaler.fit_transform(df[features_2d])
X_all = scaler_all.fit_transform(df[features_all])

print(f"Feature set 1 (2D):  {features_2d}")
print(f"Feature set 2 (All): {features_all}")
print("Data scaled using StandardScaler ✔")

# =============================================================================
# 4. OPTIMAL K — ELBOW METHOD + SILHOUETTE SCORE
# =============================================================================
print("\n" + "=" * 60)
print("4. FINDING OPTIMAL NUMBER OF CLUSTERS")
print("=" * 60)

k_range = range(2, 12)
inertias, silhouettes = [], []

for k in k_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = km.fit_predict(X_2d)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_2d, labels))
    print(f"  k={k:2d}  Inertia={km.inertia_:8.1f}  Silhouette={silhouette_score(X_2d, labels):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Optimal k Selection", fontsize=14, fontweight='bold')

# Elbow
axes[0].plot(list(k_range), inertias, 'o-', color='steelblue', linewidth=2, markersize=7)
axes[0].axvline(x=5, color='red', linestyle='--', alpha=0.7, label='k=5 (elbow)')
axes[0].set_title('Elbow Method (Within-cluster SSE)')
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')
axes[0].legend()

# Silhouette
axes[1].plot(list(k_range), silhouettes, 's-', color='darkorange', linewidth=2, markersize=7)
best_k_sil = list(k_range)[silhouettes.index(max(silhouettes))]
axes[1].axvline(x=best_k_sil, color='red', linestyle='--', alpha=0.7, label=f'Best k={best_k_sil}')
axes[1].set_title('Silhouette Score vs k')
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].legend()

plt.tight_layout()
plt.savefig("optimal_k.png", bbox_inches='tight')
plt.show()
print(f"\nBest silhouette at k={best_k_sil} — elbow visible at k=5")
print("Optimal k selection plot saved → optimal_k.png")

# =============================================================================
# 5. FINAL K-MEANS MODEL  (k=5 on Income + Spending Score)
# =============================================================================
print("\n" + "=" * 60)
print("5. FINAL K-MEANS MODEL (k=5)")
print("=" * 60)

K_FINAL = 5
km_final = KMeans(n_clusters=K_FINAL, init='k-means++', n_init=20, max_iter=500, random_state=42)
df['Cluster'] = km_final.fit_predict(X_2d)

# Evaluation metrics
sil  = silhouette_score(X_2d, df['Cluster'])
db   = davies_bouldin_score(X_2d, df['Cluster'])
iner = km_final.inertia_

print(f"\n  Final Model Metrics (k={K_FINAL})")
print(f"  {'Inertia':<30}: {iner:.2f}")
print(f"  {'Silhouette Score':<30}: {sil:.4f}  (closer to 1 = better separation)")
print(f"  {'Davies-Bouldin Index':<30}: {db:.4f}  (lower = better)")

# =============================================================================
# 6. CLUSTER VISUALISATION
# =============================================================================
print("\n" + "=" * 60)
print("6. CLUSTER VISUALISATION")
print("=" * 60)

COLORS = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
LABELS = {
    0: "Cluster 0",
    1: "Cluster 1",
    2: "Cluster 2",
    3: "Cluster 3",
    4: "Cluster 4",
}

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("K-Means Customer Segmentation (k=5)", fontsize=14, fontweight='bold')

# --- 6a. Main 2D cluster plot ---
for c in range(K_FINAL):
    mask = df['Cluster'] == c
    axes[0].scatter(
        df.loc[mask, 'Annual Income (k$)'],
        df.loc[mask, 'Spending Score (1-100)'],
        c=COLORS[c], label=f'Cluster {c}', alpha=0.8,
        edgecolors='white', linewidths=0.5, s=70
    )

# Plot centroids (inverse-transform back to original scale)
centroids_orig = scaler.inverse_transform(km_final.cluster_centers_)
axes[0].scatter(
    centroids_orig[:, 0], centroids_orig[:, 1],
    c='black', marker='X', s=200, zorder=5, label='Centroids'
)
axes[0].set_title('Income vs Spending Score — Clusters')
axes[0].set_xlabel('Annual Income (k$)')
axes[0].set_ylabel('Spending Score (1-100)')
axes[0].legend(loc='upper left', fontsize=9)

# --- 6b. Age vs Spending Score ---
for c in range(K_FINAL):
    mask = df['Cluster'] == c
    axes[1].scatter(
        df.loc[mask, 'Age'],
        df.loc[mask, 'Spending Score (1-100)'],
        c=COLORS[c], label=f'Cluster {c}', alpha=0.8,
        edgecolors='white', linewidths=0.5, s=70
    )
axes[1].set_title('Age vs Spending Score — Clusters')
axes[1].set_xlabel('Age')
axes[1].set_ylabel('Spending Score (1-100)')
axes[1].legend(loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig("clusters_2d.png", bbox_inches='tight')
plt.show()
print("Cluster plots saved → clusters_2d.png")

# --- 6c. PCA 3D-style (2-PC) overview ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_all)
explained = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(9, 7))
for c in range(K_FINAL):
    mask = df['Cluster'] == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=COLORS[c], label=f'Cluster {c}', alpha=0.8,
               edgecolors='white', linewidths=0.4, s=70)
ax.set_title(f'PCA Projection (PC1={explained[0]:.1%}, PC2={explained[1]:.1%} variance explained)')
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.legend()
plt.tight_layout()
plt.savefig("clusters_pca.png", bbox_inches='tight')
plt.show()
print("PCA projection saved → clusters_pca.png")

# =============================================================================
# 7. CLUSTER PROFILING
# =============================================================================
print("\n" + "=" * 60)
print("7. CLUSTER PROFILES")
print("=" * 60)

profile = df.groupby('Cluster').agg(
    Count         = ('CustomerID', 'count'),
    Avg_Age       = ('Age', 'mean'),
    Avg_Income    = ('Annual Income (k$)', 'mean'),
    Avg_Spending  = ('Spending Score (1-100)', 'mean'),
    Pct_Female    = ('Gender_Encoded', 'mean')
).round(1)
profile['Pct_Female'] = (profile['Pct_Female'] * 100).round(1)
print(f"\n{profile.to_string()}")

# Assign descriptive names based on income/spending pattern
segment_names = {
    0: "Standard",
    1: "Standard",
    2: "Standard",
    3: "Standard",
    4: "Standard",
}

# Auto-label by income & spending quartile
for c in profile.index:
    inc = profile.loc[c, 'Avg_Income']
    spd = profile.loc[c, 'Avg_Spending']
    if inc >= 70 and spd >= 60:
        segment_names[c] = "High Income, High Spender 🌟"
    elif inc >= 70 and spd < 45:
        segment_names[c] = "High Income, Low Spender 💼"
    elif inc < 45 and spd >= 60:
        segment_names[c] = "Low Income, High Spender 💳"
    elif inc < 45 and spd < 45:
        segment_names[c] = "Low Income, Low Spender 💰"
    else:
        segment_names[c] = "Average Customer 📊"

profile['Segment'] = pd.Series(segment_names)
df['Segment'] = df['Cluster'].map(segment_names)

print("\nSegment Labels:")
for c, name in segment_names.items():
    row = profile.loc[c]
    print(f"  Cluster {c}: {name}")
    print(f"    n={int(row['Count'])}  Age={row['Avg_Age']}  "
          f"Income=${row['Avg_Income']}k  Spending={row['Avg_Spending']}  "
          f"Female={row['Pct_Female']}%")

# =============================================================================
# 8. CLUSTER PROFILE VISUALISATION
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Cluster Profile Comparison", fontsize=14, fontweight='bold')

metrics = ['Avg_Age', 'Avg_Income', 'Avg_Spending']
titles  = ['Average Age', 'Average Annual Income (k$)', 'Average Spending Score']

for ax, metric, title in zip(axes, metrics, titles):
    bars = ax.bar(
        [f'C{i}' for i in profile.index],
        profile[metric],
        color=COLORS[:K_FINAL],
        edgecolor='white', linewidth=0.8
    )
    ax.set_title(title)
    ax.set_xlabel('Cluster')
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f'{h:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig("cluster_profiles.png", bbox_inches='tight')
plt.show()
print("\nCluster profile chart saved → cluster_profiles.png")

# =============================================================================
# 9. SAVE RESULTS
# =============================================================================
print("\n" + "=" * 60)
print("9. SAVING RESULTS")
print("=" * 60)

output_path = "Mall_Customers_Segmented.csv"
df.to_csv(output_path, index=False)
print(f"Segmented dataset saved → {output_path}")
print(f"Columns: {list(df.columns)}")

# =============================================================================
# 10. SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("10. SUMMARY")
print("=" * 60)
print(f"""
Dataset        : 200 mall customers, 5 features
Algorithm      : K-Means Clustering (k-means++ init)
Optimal k      : 5  (Elbow + Silhouette analysis)
Features used  : Annual Income (k$), Spending Score (1-100)
Scaler         : StandardScaler

Model Metrics
  Inertia           : {iner:.2f}
  Silhouette Score  : {sil:.4f}
  Davies-Bouldin    : {db:.4f}

Segments Identified:
""")
for c, name in segment_names.items():
    row = profile.loc[c]
    print(f"  [{c}] {name}  (n={int(row['Count'])})")

print("""
Files Generated:
  eda_plots.png            — Exploratory Data Analysis
  optimal_k.png            — Elbow + Silhouette for k selection
  clusters_2d.png          — 2D cluster scatter plots
  clusters_pca.png         — PCA projection of all clusters
  cluster_profiles.png     — Bar charts comparing cluster means
  Mall_Customers_Segmented.csv  — Original data + Cluster + Segment labels
""")
