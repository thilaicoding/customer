
# 1. Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

from sklearn.cluster import (
    KMeans,
    DBSCAN,
    AgglomerativeClustering
)

from sklearn.metrics import silhouette_score


# 2. Streamlit Page Configuration
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)


# 3. Application Title
st.title("🛍️ Mall Customer Segmentation")

st.write(
    "Customer Segmentation using "
    "K-Means, DBSCAN and Hierarchical Clustering"
)


# 4. Upload Dataset
uploaded_file = st.file_uploader(
    "Upload Mall_Customers.csv",
    type=["csv"]
)


if uploaded_file is not None:

    # Read Dataset
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Dataset Information
    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.metric("Total Customers", df.shape[0])
    col2.metric("Total Columns", df.shape[1])

    st.write("Missing Values:")
    st.write(df.isnull().sum())

    # 5. Select Features
    required_columns = [
        'Annual Income (k$)',
        'Spending Score (1-100)'
    ]

    if not all(col in df.columns for col in required_columns):

        st.error("Required dataset columns are missing.")

        st.stop()

    X = df[required_columns].dropna()

    # 6. Standardize Data
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # 7. Select Clustering Algorithm
    st.subheader("Model Configuration")

    algorithm = st.selectbox(
        "Select Clustering Algorithm",
        [
            "K-Means",
            "DBSCAN",
            "Hierarchical Clustering"
        ]
    )

    # 8. Algorithm Parameters

    if algorithm == "K-Means":

        k = st.slider(
            "Select Number of Clusters",
            min_value=2,
            max_value=10,
            value=5
        )

    elif algorithm == "DBSCAN":

        eps = st.slider(
            "Select Epsilon (EPS)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1
        )

        min_samples = st.slider(
            "Select Minimum Samples",
            min_value=2,
            max_value=20,
            value=5
        )

    else:

        n_clusters = st.slider(
            "Select Number of Clusters",
            min_value=2,
            max_value=10,
            value=5
        )

        linkage = st.selectbox(
            "Select Linkage Method",
            ["ward", "complete", "average", "single"]
        )

    # 9. Train Clustering Model
    if st.button("Train Clustering Model"):

        if algorithm == "K-Means":

            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )

            labels = model.fit_predict(X_scaled)

        elif algorithm == "DBSCAN":

            model = DBSCAN(
                eps=eps,
                min_samples=min_samples
            )

            labels = model.fit_predict(X_scaled)

        else:

            model = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=linkage
            )

            labels = model.fit_predict(X_scaled)

        st.success(
            f"{algorithm} Model Trained Successfully!"
        )

        # 10. Predicted Clusters
        st.subheader("Predicted Clusters")

        st.write(labels)

        # 11. Model Evaluation
        st.subheader("Model Evaluation")

        if algorithm == "DBSCAN":

            # Exclude noise points (-1)
            valid_mask = labels != -1

            evaluation_data = X_scaled[valid_mask]

            evaluation_labels = labels[valid_mask]

            noise_count = np.sum(labels == -1)

            number_of_clusters = len(
                set(labels) - {-1}
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Number of Clusters",
                number_of_clusters
            )

            col2.metric(
                "Noise Points",
                int(noise_count)
            )

        else:

            evaluation_data = X_scaled

            evaluation_labels = labels

            st.metric(
                "Number of Clusters",
                len(set(labels))
            )

        # Silhouette Score
        if (
            len(set(evaluation_labels)) >= 2
            and len(set(evaluation_labels)) < len(evaluation_labels)
        ):

            score = silhouette_score(
                evaluation_data,
                evaluation_labels
            )

            st.metric(
                "Silhouette Score",
                round(score, 4)
            )

        else:

            st.warning(
                "Silhouette Score cannot be calculated. "
                "The model must produce at least two valid clusters."
            )

        # 12. Visualize Clusters
        st.subheader("Customer Segmentation Visualization")

        fig, ax = plt.subplots(figsize=(9, 5))

        scatter = ax.scatter(
            X['Annual Income (k$)'],
            X['Spending Score (1-100)'],
            c=labels,
            cmap='rainbow',
            s=50
        )

        ax.set_xlabel("Annual Income (k$)")

        ax.set_ylabel("Spending Score (1-100)")

        ax.set_title(
            f"{algorithm} - Mall Customer Segmentation"
        )

        ax.legend(
            *scatter.legend_elements(),
            title="Clusters"
        )

        st.pyplot(fig)

        # 13. Display Customer Assignments
        st.subheader("Customer Cluster Assignments")

        results = X.copy()

        results['Cluster'] = labels

        st.dataframe(results.head(10))

        # 14. Cluster Distribution
        st.subheader("Cluster Distribution")

        cluster_counts = (
            results['Cluster']
            .value_counts()
            .sort_index()
        )

        st.bar_chart(cluster_counts)

else:

    st.info(
        "Please upload your Mall_Customers.csv file to begin."
    )
