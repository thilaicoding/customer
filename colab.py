
# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import (
    KMeans,
    DBSCAN,
    AgglomerativeClustering
)

from sklearn.metrics import silhouette_score


# 2. Load Dataset
df = pd.read_csv('Mall_Customers.csv')

print("Dataset Preview:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Select Features
X = df[
    ['Annual Income (k$)', 'Spending Score (1-100)']
].dropna()


# 4. Split Dataset
X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)


# 5. Standardize Data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# 6. Select Clustering Algorithm
print("\nSelect Clustering Algorithm:")
print("1. K-Means Clustering")
print("2. DBSCAN Clustering")
print("3. Hierarchical Clustering")

choice = int(input("\nEnter your choice (1/2/3): "))


# 7. Train Clustering Model

if choice == 1:

    # K-Means Clustering
    model = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    )

    model.fit(X_train_scaled)

    y_pred = model.predict(X_test_scaled)

    algorithm_name = "K-Means Clustering"


elif choice == 2:

    # DBSCAN Clustering
    model = DBSCAN(
        eps=0.5,
        min_samples=5
    )

    # DBSCAN does not support predict()
    # Fit the model on the complete dataset
    X_scaled = scaler.fit_transform(X)

    y_pred = model.fit_predict(X_scaled)

    X_test_scaled = X_scaled

    algorithm_name = "DBSCAN Clustering"


elif choice == 3:

    # Hierarchical Clustering
    model = AgglomerativeClustering(
        n_clusters=5,
        linkage='ward'
    )

    # Hierarchical clustering does not support predict()
    # Fit the model on the complete dataset
    X_scaled = scaler.fit_transform(X)

    y_pred = model.fit_predict(X_scaled)

    X_test_scaled = X_scaled

    algorithm_name = "Hierarchical Clustering"


else:

    raise ValueError("Invalid choice! Select 1, 2 or 3.")


print("\n", algorithm_name, "Model Trained Successfully!")


# 8. Display Predicted Clusters
print("\nPredicted Clusters:")
print(y_pred)


# 9. Evaluate Model

if choice == 2:

    # Remove noise points from DBSCAN evaluation
    valid_mask = y_pred != -1

    evaluation_data = X_test_scaled[valid_mask]

    evaluation_labels = y_pred[valid_mask]

else:

    evaluation_data = X_test_scaled

    evaluation_labels = y_pred


# Calculate Silhouette Score
if (
    len(set(evaluation_labels)) >= 2
    and len(set(evaluation_labels)) < len(evaluation_labels)
):

    score = silhouette_score(
        evaluation_data,
        evaluation_labels
    )

    print("\nSilhouette Score:", round(score, 4))

else:

    print("\nSilhouette Score cannot be calculated.")


# 10. Visualize Clusters
plt.figure(figsize=(8, 5))

scatter = plt.scatter(
    X_test_scaled[:, 0],
    X_test_scaled[:, 1],
    c=y_pred,
    cmap='rainbow',
    s=50
)

plt.xlabel('Annual Income (Standardized)')
plt.ylabel('Spending Score (Standardized)')

plt.title(algorithm_name + ' - Mall Customer Segmentation')

plt.colorbar(scatter, label='Cluster')

plt.show()


# 11. Display Results
results = pd.DataFrame(
    X_test_scaled,
    columns=['Annual Income', 'Spending Score']
)

results['Cluster'] = y_pred

print("\nCustomer Cluster Assignments:")
print(results.head(10))


# 12. Cluster Distribution
print("\nCluster Distribution:")

print(
    results['Cluster']
    .value_counts()
    .sort_index()
)


# 13. Number of Clusters
number_of_clusters = len(set(y_pred))

if choice == 2:
    number_of_clusters = len(set(y_pred) - {-1})

    noise_points = np.sum(y_pred == -1)

    print("\nNumber of Noise Points:", noise_points)

print("\nTotal Number of Clusters:", number_of_clusters)
