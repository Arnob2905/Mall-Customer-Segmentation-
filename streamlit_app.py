# ## Unsupervised Learning — PR 1
# ### Mall Customer Segmentation using K-Means, Agglomerative Hierarchical Clustering and DBSCAN

# ## Task 1: Data Loading & Exploratory Data Analysis (EDA)
# 
# **Objective:** Load and inspect the mall customer data, prepare column names and gender encoding, and explore the distributions and relationships between features.  
# **Expected output:** Dataset inspection, three histograms with KDE, a pairplot, a correlation heatmap, and a 3–5 point EDA summary.

#Importing Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import LabelEncoder,StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score


import streamlit as st
import io, builtins

# --- Streamlit replacements for notebook-only functions ---
def display(obj=None, *a, **k):
    if hasattr(obj, "data") and hasattr(obj, "to_html"):   # pandas Styler
        st.dataframe(obj)
    elif isinstance(obj, (pd.DataFrame, pd.Series)):
        st.dataframe(obj)
    else:
        st.write(obj)

def print(*args, sep=" ", **k):
    st.text(sep.join(str(x) for x in args))

def _show(*a, **k):
    st.pyplot(plt.gcf())
    plt.close("all")
plt.show = _show

def df_info(d):
    buf = io.StringIO(); d.info(buf=buf); st.text(buf.getvalue())

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["axes.titlecolor"] = "black"
plt.rcParams["axes.edgecolor"] = "darkblue"
RANDOM_STATE = 42


# 1.1 Load the dataset
df_raw = pd.read_csv("Mall_Customers.csv")

print("First five rows:")
df_raw.head()


print("Dataset information:")
df_info(df_raw)

print("Descriptive statistics:")
display(df_raw.describe(include='all'))

print("Shape:", df_raw.shape)

print("Missing values per column:")
df_raw.isnull().sum()

print("Duplicate rows:", df_raw.duplicated().sum())

# 1.2 Rename columns and drop CustomerID
df = df_raw.rename(columns={
    "Annual Income (k$)": "Annual_Income",
    "Spending Score (1-100)": "Spending_Score"
}).drop(columns=["CustomerID"])

print("Prepared columns:", df.columns.tolist())
df.head()

# 1.3 Encode Gender: Female=0, Male=1
gender_encoder = LabelEncoder()
df["Gender"] = gender_encoder.fit_transform(df["Gender"])

gender_mapping = dict(zip(gender_encoder.classes_,
                          gender_encoder.transform(gender_encoder.classes_)))
print("Gender encoding:", gender_mapping)
display(df.head())

# 1.4 Univariate distributions with KDE
for feature in ["Age", "Annual_Income", "Spending_Score"]:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x=feature, kde=True, bins=15, color="red")
    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.show()
    

# 1.5 Pairplot and correlation heatmap
sns.pairplot(df,hue=None, diag_kind="hist", diag_kws={"color": "red"})
plt.suptitle("Pairplot — Mall Customer Features", y=1.02, color="black")
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap — Mall Customer Features")
plt.tight_layout()
plt.show()

# ### 1.6 EDA Summary
# 
# - The dataset contains **200 customers and 5 original columns**. There are no missing values or duplicate records, so no imputation or duplicate removal is required.
# - `CustomerID` is an identifier, not a behavioural measurement, so it is removed before modelling. `Gender` is encoded as Female = 0 and Male = 1.
# - The pairplot should be inspected for visible groupings and overlaps in the feature pairs; histograms show each feature's individual distribution.
# - `Annual_Income` and `Spending_Score` are selected for the main clustering visualisations because together they describe customers' purchasing power and mall spending behaviour and can be plotted directly in two dimensions.
# - Correlation describes linear association, not proof of customer segments. Clustering is therefore used to explore group structure rather than treating correlation alone as evidence of clusters.

# ## Task 2: Feature Scaling & Feature Selection
# 
# **Objective:** Standardise the numeric features and select the two features used consistently in the primary clustering tasks.  
# **Expected output:** `df_scaled` containing scaled Age, Annual_Income and Spending_Score, plus `df_2f` containing the two clustering features.

# 2.1 Scale Age, Annual_Income and Spending_Score; do not scale binary Gender
scaler = StandardScaler()
numeric_features = ["Age", "Annual_Income", "Spending_Score"]

df_scaled = pd.DataFrame(
    scaler.fit_transform(df[numeric_features]),
    columns=numeric_features,
    index=df.index
)
display(df_scaled.head())
print("Scaled feature means (approximately 0):")
display(df_scaled.mean().round(4))
print("Scaled feature standard deviations (approximately 1):")
display(df_scaled.std(ddof=0).round(4))

# 2.2 Select the primary two-feature subset
df_2f = df_scaled[["Annual_Income", "Spending_Score"]].copy()
display(df_2f.head())
print("df_2f shape:", df_2f.shape)

# ### 2.3 Why StandardScaler is required
# 
# StandardScaler is required because it is used to transforms each selected numeric feature to a common scale (mean approximately 0 and standard deviation approximately 1). K-Means, Agglomerative clustering with Ward linkage, and DBSCAN rely on distances. If features remain on different scales, a feature with a larger numeric range can dominate distance calculations and distort the clusters. In this dataset Annual Income ranges approximately from 15 to 137, while Spending Score ranges from 1 to 100. Scaling prevents raw measurement magnitude from unfairly controlling the result. `Gender` is already binary and is not included in the scaled feature matrix. The main tasks use `df_2f`; using all four prepared features is a valid extension and is tested in Task 6.

# ## Task 3: K-Means Clustering
# 
# **Objective:** Find a suitable number of clusters, fit K-Means, visualise the clusters and centroids, and profile the resulting customer segments.  
# **Expected output:** Elbow and silhouette plots, a fitted K-Means model, a labelled scatter plot with black X centroids, and a cluster profile table.

# 3.1 Elbow method: k = 1 to 10  wcss and inertia are the same, so we can use either. Here we will use wcss (within-cluster sum of squares).
wcss = []
k_values = range(1, 11)

for k in k_values:
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    model.fit(df_2f)
    wcss.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), wcss, marker="o")
plt.axvline(5, color="red", linestyle="--", label="Candidate elbow: k=5")
plt.title("Elbow Method — Optimal k for K-Means")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.legend()
plt.tight_layout()
plt.show()

inertia_table = pd.DataFrame({"k": list(k_values), " Inertia(wcss)": wcss})
display(inertia_table)

# **How to interpret the Elbow Method:** Inertia or WCSS (Within Clusters sum of squared) is the sum of squared distances between each observation and the centroid of its assigned cluster. It always decreases as more clusters are added. The useful point is where the reduction starts becoming less pronounced (the elbow): adding further clusters then gives smaller improvements relative to the added complexity. The plot is used together with the silhouette score rather than selecting k from inertia alone.

# 3.2 Silhouette score: k = 2 to 10
silhouette_results = []
for k in range(2, 11):
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(df_2f)
    silhouette_results.append({
        "k": k,
        "Silhouette Score": silhouette_score(df_2f, labels)
    })

silhouette_kmeans_df = pd.DataFrame(silhouette_results)
display(silhouette_kmeans_df)

plt.figure(figsize=(8, 5))
plt.plot(silhouette_kmeans_df["k"], silhouette_kmeans_df["Silhouette Score"],
         marker="o", color="red")
best_silhouette_k = int(silhouette_kmeans_df.loc[
    silhouette_kmeans_df["Silhouette Score"].idxmax(), "k"])
plt.axvline(best_silhouette_k, color="black", linestyle="--",
            label=f"Highest score: k={best_silhouette_k}")
plt.title("Silhouette Score — K-Means")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 11))
plt.legend()
plt.tight_layout()
plt.show()

print("Silhouette-selected k:", best_silhouette_k)

# **Elbow and silhouette decision:** The elbow plot indicates where inertia begins to flatten, while the silhouette score measures how similar each point is to its own cluster compared with other clusters (higher is better). For this dataset, k=5 is the typical and data-supported choice when the elbow and silhouette evidence are considered together. If the two methods suggest different values, the difference is expected: inertia rewards compactness and decreases with every added cluster, whereas silhouette balances cohesion and separation. The final choice should also remain interpretable for the business.

# 3.3 Fit the final K-Means model
kmeans_k = 5
kmeans = KMeans(n_clusters=kmeans_k, random_state=RANDOM_STATE, n_init=10)
df["KMeans_Cluster"] = kmeans.fit_predict(df_2f)

print("K-Means cluster counts:")
display(df["KMeans_Cluster"].value_counts().sort_index())

# 3.4 Visualise K-Means clusters and centroids(mean point of each cluster)
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df, x="Annual_Income", y="Spending_Score",
    hue="KMeans_Cluster", palette="Set1", s=65
)
plt.scatter(
    kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
    c="black", marker="X", s=220, label="Centroids"
)
plt.title("K-Means Clustering — Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1–100)")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()

# 3.5 Cluster profile table and descriptive segment names
kmeans_profile = df.groupby("KMeans_Cluster")[
    ["Age", "Annual_Income", "Spending_Score"]
].mean().round(2)
display(kmeans_profile.style.format("{:.2f}"))

def segment_name(income, spending, income_mid, spending_mid):
    income_level = "High Income" if income >= income_mid else "Low Income"
    spending_level = "High Spenders" if spending >= spending_mid else "Low Spenders"
    return f"{income_level}, {spending_level}"

income_mid = df["Annual_Income"].median()
spending_mid = df["Spending_Score"].median()
kmeans_segment_names = {}
for cluster_id, row in kmeans_profile.iterrows():
    kmeans_segment_names[int(cluster_id)] = segment_name(
        row["Annual_Income"], row["Spending_Score"], income_mid, spending_mid
    )

kmeans_profile_named = kmeans_profile.copy()
kmeans_profile_named.insert(
    0, "Segment",
    [kmeans_segment_names[int(i)] for i in kmeans_profile_named.index]
)
display(kmeans_profile_named)

# **Business interpretation:** The profile table gives the average age, annual income and spending score for each K-Means group. Segment labels are assigned from each cluster's income and spending averages relative to the dataset medians. High-income/high-spending customers are strong candidates for premium loyalty benefits; high-income/low-spending customers may respond to personalised premium experiences; low-income/high-spending customers can be offered value bundles; and low-income/low-spending customers may respond to budget promotions. Any segment with a mixed profile should receive a tailored offer based on its actual averages.

# ## Task 4: Agglomerative Hierarchical Clustering
# 
# **Objective:** Use Ward linkage and a dendrogram to inspect hierarchical grouping, fit AgglomerativeClustering, and compare its assignments and profiles with K-Means.  
# **Expected output:** Ward dendrogram with cut line, hierarchical cluster scatter plot, side-by-side comparison, and profile comparison.

# Perform hierarchical clustering
# 'ward' linkage minimizes the variance of the clusters being merged
linked = linkage(df_2f, method='ward')
# A horizontal cut between these merge heights leaves five groups.
dendrogram_cut = (linked[-6, 2] + linked[-5, 2]) / 2
# Plot the dendrogram
plt.figure(figsize=(14, 6))
dendrogram(linked,truncate_mode="lastp", p=30, leaf_rotation=90,
           leaf_font_size=9, show_contracted=True)
plt.axhline(y=dendrogram_cut, color="black", linestyle="--",
            label=f"Illustrative cut for 5 clusters (distance={dendrogram_cut:.2f})")
plt.title("Dendrogram — Agglomerative Hierarchical Clustering (Ward Linkage)")
plt.xlabel("Merged observations / groups")
plt.ylabel("Ward distance")
plt.legend()
plt.tight_layout()
plt.show()
print("Dendrogram cut height:", round(dendrogram_cut, 3))

# **How to read the dendrogram:** Each leaf begins as an individual observation. Branches join observations or previously formed groups; the vertical height indicates the dissimilarity at which they merge. A horizontal cut across the tree determines the number of clusters by counting the branches it intersects. Ward linkage merges groups in a way that minimises the increase in within-cluster sum of squares (within-cluster variance). A large vertical gap between merges can indicate a useful cut because it avoids joining groups that are relatively dissimilar.

# 4.2 Fit Agglomerative model using the five-cluster cut
hierarchical = AgglomerativeClustering(n_clusters=5, linkage="ward")
df["Hier_Cluster"] = hierarchical.fit_predict(df_2f)

print("Hierarchical cluster counts:")
display(df["Hier_Cluster"].value_counts().sort_index())

# 4.3 Visualise hierarchical clusters
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df, x="Annual_Income", y="Spending_Score",
    hue="Hier_Cluster", palette="Set1", s=65
)
plt.title("Agglomerative Hierarchical Clustering — Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1–100)")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()

# 4.4 Side-by-side comparison: same axes and colour concept
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
sns.scatterplot(data=df, x="Annual_Income", y="Spending_Score",
                hue="KMeans_Cluster", palette="Set1", ax=axes[0], s=45, legend=False)
axes[0].set_title("K-Means")
sns.scatterplot(data=df, x="Annual_Income", y="Spending_Score",
                hue="Hier_Cluster", palette="Set1", ax=axes[1], s=45, legend=False)
axes[1].set_title("Agglomerative Hierarchical")
for ax in axes:
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1–100)")
fig.suptitle("K-Means vs Hierarchical Clustering", color="black")
plt.tight_layout()
plt.show()

agreement = (df["KMeans_Cluster"] == df["Hier_Cluster"]).mean()
print(f"Raw numeric label agreement (labels are arbitrary): {agreement:.1%}")
print("Compare the spatial group boundaries visually; cluster numbers themselves are not identities.")

# **Comparison explanation:** K-Means is centroid-based: it assigns each point to the nearest centroid and updates centroids iteratively. Agglomerative clustering is connectivity/hierarchy-based: it repeatedly merges the closest groups according to Ward's criterion. The broad income/spending segments may look similar, but customers near boundaries can be assigned differently because the methods construct clusters differently. Cluster IDs are arbitrary, so equal numeric labels do not necessarily mean the same segment; compare their plotted locations and mean profiles instead.

# 4.5 Hierarchical cluster profile table and comparison
hier_profile = df.groupby("Hier_Cluster")[
    ["Age", "Annual_Income", "Spending_Score"]
].mean().round(2)
display(hier_profile.style.format("{:.2f}"))

hier_profile_named = hier_profile.copy()
hier_profile_named.insert(
    0, "Segment",
    [segment_name(row["Annual_Income"], row["Spending_Score"],
                  income_mid, spending_mid)
     for _, row in hier_profile_named.iterrows()]
)
display(hier_profile_named)
print("K-Means profiles:")
display(kmeans_profile_named)

# ## Task 5: DBSCAN Clustering
# 
# **Objective:** Estimate DBSCAN's neighbourhood radius, test combinations of `eps` and `min_samples`, fit the selected model, and interpret clusters and noise.  
# **Expected output:** 4-NN distance plot, parameter grid-search table, DBSCAN scatter plot with black X noise markers, and a conceptual comparison with K-Means.

# 5.1 4-nearest-neighbour distance plot for eps estimation
from sklearn.neighbors import NearestNeighbors

neighbors = NearestNeighbors(n_neighbors=4)
neighbors_fit = neighbors.fit(df_2f)
distances, indices = neighbors_fit.kneighbors(df_2f)
k_distances = np.sort(distances[:, 3])

plt.figure(figsize=(9, 5))
plt.plot(k_distances)
plt.title("4-NN Distance Plot — Estimating DBSCAN eps")
plt.xlabel("Points sorted by 4th-nearest-neighbour distance")
plt.ylabel("4th-nearest-neighbour distance")
plt.tight_layout()
plt.show()

# **Epsilon selection:** The k-distance plot sorts each observation's distance to its fourth nearest neighbour. A bend or knee can suggest a radius (`eps`) that separates dense neighbourhoods from more isolated observations. This plot is a guide, not an automatic answer; the grid search below checks the resulting cluster count, noise count and silhouette score.

# 5.2 Grid search over the exact eps and min_samples values in the brief
dbscan_grid_rows = []
for eps in [0.2, 0.3, 0.4, 0.5, 0.6]:
    for min_samples in [3, 4, 5, 6]:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(df_2f)
        cluster_labels = set(labels) - {-1}
        n_clusters = len(cluster_labels)
        n_noise = int(np.sum(labels == -1))
        non_noise = labels != -1

        # Silhouette is defined only when at least two non-noise clusters remain.
        if n_clusters >= 2 and non_noise.sum() > n_clusters:
            score = silhouette_score(df_2f.loc[non_noise], labels[non_noise])
        else:
            score = np.nan

        dbscan_grid_rows.append({
            "eps": eps,
            "min_samples": min_samples,
            "n_clusters": n_clusters,
            "noise_points": n_noise,
            "Silhouette Score (non-noise)": score
        })

dbscan_grid = pd.DataFrame(dbscan_grid_rows)
display(dbscan_grid.round(4))

# **Chosen DBSCAN settings:** `eps=0.4` and `min_samples=5` are used as a practical balance for this dataset: the combination yields multiple groups while retaining a manageable number of noise points. The grid table should be reviewed alongside the k-distance curve. A parameter combination with fewer noise points is not automatically better if it collapses the data into one cluster or merges distinct customer groups.

# 5.3 Fit final DBSCAN model
chosen_eps = 0.4
chosen_min_samples = 5
dbscan = DBSCAN(eps=chosen_eps, min_samples=chosen_min_samples)
df["DBSCAN_Cluster"] = dbscan.fit_predict(df_2f)

print("DBSCAN labels (-1 represents noise):")
display(df["DBSCAN_Cluster"].value_counts().sort_index())
print("Number of DBSCAN clusters (excluding noise):",
      len(set(df["DBSCAN_Cluster"]) - {-1}))
print("Number of noise points:", int((df["DBSCAN_Cluster"] == -1).sum()))

# 5.4 Visualise DBSCAN clusters and noise separately
plt.figure(figsize=(9, 6))
non_noise_df = df[df["DBSCAN_Cluster"] != -1]
noise_df = df[df["DBSCAN_Cluster"] == -1]

sns.scatterplot(data=non_noise_df, x="Annual_Income", y="Spending_Score",
                hue="DBSCAN_Cluster", palette="Set1", s=65)
if not noise_df.empty:
    plt.scatter(noise_df["Annual_Income"], noise_df["Spending_Score"],
                c="black", marker="x", s=75, label="Noise (-1)")
plt.title("DBSCAN Clustering — Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1–100)")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()

# **DBSCAN parameter explanation:** `eps` is the maximum neighbourhood distance for two points to be considered neighbours. `min_samples` is the minimum number of points required in an `eps`-neighbourhood for a point to qualify as a core point. DBSCAN grows clusters from dense regions. Points that are not reachable from a dense region are labelled `-1` (noise); they are not forced into a cluster.

# ### 5.5 DBSCAN vs K-Means — Shape Detection
# 
# 1. **Number of clusters:** DBSCAN infers clusters from density and does not require k in advance. K-Means requires the number of clusters to be supplied.
# 2. **Cluster shape:** DBSCAN can identify non-spherical and irregularly shaped dense regions. K-Means works best when clusters are reasonably compact around centroids.
# 3. **Noise handling:** DBSCAN can label low-density observations as noise (`-1`). K-Means assigns every observation to a cluster.
# 4. **Sensitivity:** DBSCAN depends on `eps` and `min_samples`; different density levels can be difficult to represent with one global radius. K-Means depends on k and initial centroid placement (controlled here with `random_state=42` and `n_init=10`).
# 5. **Mall dataset interpretation:** K-Means and Hierarchical are configured for five segments, while DBSCAN's number of groups depends on the density parameters. Compare the plotted income/spending regions to identify stable broad segments; do not assume cluster IDs are equivalent across algorithms.

# ## Task 6: Algorithm Comparison & Business Insights
# 
# **Objective:** Compare the three algorithms visually and numerically, then translate the customer segments into practical marketing recommendations.  
# **Expected output:** Three-panel scatter figure, metrics summary table, and a structured business insight report.

# 6.1 Three-panel comparison figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)

sns.scatterplot(data=df, x="Annual_Income", y="Spending_Score",
                hue="KMeans_Cluster", palette="Set1", s=40,
                ax=axes[0], legend=False)
axes[0].set_title("K-Means")

sns.scatterplot(data=df, x="Annual_Income", y="Spending_Score",
                hue="Hier_Cluster", palette="Set1", s=40,
                ax=axes[1], legend=False)
axes[1].set_title("Agglomerative Hierarchical")

db_non_noise = df[df["DBSCAN_Cluster"] != -1]
db_noise = df[df["DBSCAN_Cluster"] == -1]
sns.scatterplot(data=db_non_noise, x="Annual_Income", y="Spending_Score",
                hue="DBSCAN_Cluster", palette="Set1", s=40,
                ax=axes[2], legend=False)
if not db_noise.empty:
    axes[2].scatter(db_noise["Annual_Income"], db_noise["Spending_Score"],
                    c="black", marker="x", s=45)
axes[2].set_title("DBSCAN (black x = noise)")

for ax in axes:
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1–100)")
fig.suptitle("Clustering Algorithm Comparison — Mall Customer Segmentation",
             color="red", fontsize=14)
plt.tight_layout()
plt.show()

# 6.2 Metrics summary: silhouette, Davies-Bouldin and Calinski-Harabasz
def clustering_metrics(name, labels, X, exclude_noise=False):
    labels = np.asarray(labels)
    mask = labels != -1 if exclude_noise else np.ones(len(labels), dtype=bool)
    X_eval = np.asarray(X)[mask]
    labels_eval = labels[mask]
    n_clusters = len(set(labels_eval))

    if n_clusters >= 2 and len(labels_eval) > n_clusters:
        sil = silhouette_score(X_eval, labels_eval)
       
    else:
        sil = np.nan, np.nan, np.nan

    return {
        "Algorithm": name,
        "n_clusters": n_clusters,
        "Silhouette Score": sil,
        "Noise Points Excluded": int((labels == -1).sum()) if exclude_noise else 0
    }

metrics_summary = pd.DataFrame([
    clustering_metrics("K-Means", df["KMeans_Cluster"], df_2f),
    clustering_metrics("Agglomerative Hierarchical", df["Hier_Cluster"], df_2f),
    clustering_metrics("DBSCAN", df["DBSCAN_Cluster"], df_2f, exclude_noise=True)
])
display(metrics_summary.round(4))

# 6.3 Business insight report — use actual K-Means cluster profiles
business_actions = {
    "High Income, High Spenders": "Offer premium loyalty rewards, early access to launches and VIP experiences.",
    "High Income, Low Spenders": "Use personalised recommendations, premium demonstrations and limited-time experience offers.",
    "Low Income, High Spenders": "Promote value bundles, points multipliers and affordable add-on offers.",
    "Low Income, Low Spenders": "Use budget-friendly promotions, seasonal discounts and entry-level loyalty incentives."
}

business_report = kmeans_profile_named.copy()
business_report["Marketing Action"] = [
    business_actions.get(name, "Use a targeted offer based on this segment's income and spending profile.")
    for name in business_report["Segment"]
]
display(business_report)

# ### Business Insights for Mall Management
# 
# **(a) Customer segments:** K-Means is used as the primary interpretation because it provides a clear five-segment view in the Annual Income vs Spending Score space. The profile table above reports each segment's actual average age, income and spending score. Segment names are based on the observed profile, not on assumptions about individual customers.
# 
# **(b) One targeted marketing action per segment:** The table above provides one action for each identified segment. Premium loyalty and VIP experiences are suitable for high-income/high-spending customers; personalised premium experiences can encourage high-income/low-spending customers to spend more; value bundles can retain low-income/high-spending customers; and budget promotions can engage low-income/low-spending customers. If the data produces more than one cluster with the same broad name, management should further distinguish them using the actual average age and score values.
# 
# **(c) Recommended algorithm for deployment:** K-Means is recommended as the initial operational segmentation method for this dataset because it is straightforward to explain, produces a fixed number of groups, and supports clear centroid and profile interpretation. DBSCAN is valuable when cluster shapes are unknown and outlier/noise detection is important. Agglomerative Hierarchical clustering is useful when management needs to inspect a hierarchy of group merges through a dendrogram. The final choice should be validated against business outcomes before being used for customer targeting.
