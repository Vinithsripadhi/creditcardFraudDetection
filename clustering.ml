# clustering model hierachial :----

import numpy as np
import pandas as pd

np.random.seed(42)

# Create 3 clusters manually
cluster1 = np.random.randint(10000, 40000, (100, 2))
cluster2 = np.random.randint(40000, 70000, (100, 2))
cluster3 = np.random.randint(70000, 100000, (100, 2))

# Combine all clusters
data = np.vstack((cluster1, cluster2, cluster3))

# Convert to DataFrame
df = pd.DataFrame(data, columns=["Feature1", "Feature2"])

# print(df.head())
# print("Total rows:", len(df))



from sklearn.cluster import AgglomerativeClustering

# Create model
model = AgglomerativeClustering(n_clusters=3)

# Fit and predict
df["Cluster"] = model.fit_predict(df)

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

# Create linkage matrix
linked = linkage(df[["Feature1", "Feature2"]], method='ward')

# Plot dendrogram
plt.figure(figsize=(10, 5))
dendrogram(linked)
plt.title("Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()


plt.figure(figsize=(8,6))

for i in range(3):
    cluster_data = df[df["Cluster"] == i]
    plt.scatter(cluster_data["Feature1"], cluster_data["Feature2"], label=f"Cluster {i}")

plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.legend()
plt.title("Hierarchical Clustering Result")
plt.show()