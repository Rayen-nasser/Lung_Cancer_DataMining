
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram

from io import BytesIO
# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Lung Cancer Data Mining",
    page_icon="🫁",
    layout="wide"
)

# ==========================================
# 2. PROJECT CONFIGURATION
# ==========================================

DATA_PATH = Path(__file__).parent / "data" / "cancer_des_poumons.csv"
PCA_VARIANCE_TARGET = 0.90

# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("🫁 Lung Cancer Data Mining")
st.markdown(
    "### Medical Data Analysis and Data Mining System"
)

st.divider()

# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("Navigation")
st.sidebar.markdown("### Dataset Management")

uploaded_file = st.sidebar.file_uploader(
    "Import your CSV dataset",
    type=["csv"]
)

# ==========================================
# 5. LOAD DATASET
# ==========================================

df = None

try:
    if uploaded_file is not None:
        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python"
        )
        st.sidebar.success("Uploaded dataset loaded!")

    elif DATA_PATH.exists():
        df = pd.read_csv(
            DATA_PATH,
            sep=None,
            engine="python"
        )
        st.sidebar.success("Default dataset loaded!")

    else:
        st.warning(
            "Please upload your CSV dataset to continue."
        )

except Exception as e:
    st.error(f"Error loading dataset: {e}")

# ==========================================
# 6. DATASET OVERVIEW
# ==========================================

if df is not None:

    st.header("1. Dataset Overview")

    # Dataset statistics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Observations", df.shape[0])

    with col2:
        st.metric("Features", df.shape[1])

    with col3:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with col4:
        st.metric(
            "Duplicated Rows",
            int(df.duplicated().sum())
        )

    # Dataset preview
    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    # Dataset information
    st.subheader("Dataset Information")

    tab1, tab2, tab3 = st.tabs([
        "Data Types",
        "Missing Values",
        "Descriptive Statistics"
    ])

    with tab1:
        types_df = pd.DataFrame({
            "Feature": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })
        st.dataframe(types_df, use_container_width=True)

    with tab2:
        missing_df = pd.DataFrame({
            "Missing Values": df.isnull().sum(),
            "Percentage (%)": (
                df.isnull().mean() * 100
            ).round(2)
        })
        st.dataframe(
            missing_df,
            use_container_width=True
        )

    with tab3:
        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

# ==========================================
# 7. DATA PREPROCESSING
# ==========================================

    st.divider()
    st.header("2. Data Preprocessing")

    # Initialize processed dataset
    if "processed_df" not in st.session_state:
        st.session_state.processed_df = df.copy()

    if "scaled_df" not in st.session_state:
        st.session_state.scaled_df = None

    processed_df = st.session_state.processed_df

    st.markdown(
        "Apply preprocessing operations to prepare "
        "the dataset for further analysis."
    )

    # ------------------------------------------
    # 2.1 HANDLE MISSING VALUES
    # ------------------------------------------

    st.subheader("2.1 Handling Missing Values")

    missing_count = int(processed_df.isnull().sum().sum())

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Remaining Missing Values", missing_count)

    with col2:
        st.metric(
            "Missing Cells Before Processing",
            int(df.isnull().sum().sum())
        )

    if missing_count > 0:

        if st.button("Handle Missing Values", key="impute"):

            numeric_columns = (
                processed_df.select_dtypes(include="number").columns
            )

            for column in numeric_columns:
                processed_df[column] = processed_df[column].fillna(
                    processed_df[column].mean()
                )

            st.session_state.processed_df = processed_df
            st.session_state.scaled_df = None

            st.success("Missing values handled successfully!")
            st.rerun()

    else:
        st.success("No missing values remaining!")

    st.write("Dataset after missing-value treatment:")
    st.dataframe(processed_df.head(), use_container_width=True)

    # ------------------------------------------
    # 2.2 ENCODING CATEGORICAL VARIABLES
    # ------------------------------------------

    st.subheader("2.2 Encoding Categorical Variables")

    if "GENDER" in processed_df.columns:

        st.write("Original categorical variable: GENDER")

        if st.button("Encode Gender", key="encode"):

            processed_df["GENDER"] = (
                processed_df["GENDER"]
                .map({"M": 1, "F": 0})
                .fillna(processed_df["GENDER"])
            )

            st.session_state.processed_df = processed_df
            st.session_state.scaled_df = None

            st.success("Gender encoded successfully!")
            st.rerun()

    st.write("Current data types:")

    st.dataframe(
        pd.DataFrame({
            "Feature": processed_df.columns,
            "Data Type": processed_df.dtypes.astype(str).values
        }),
        use_container_width=True
    )

    # ------------------------------------------
    # 2.3 DATA STANDARDIZATION
    # ------------------------------------------

    st.subheader("2.3 Data Standardization")

    st.markdown(
        "Standardization transforms numerical features "
        "to have approximately zero mean and unit variance."
    )

    from sklearn.preprocessing import StandardScaler

    if st.button("Apply Standardization", key="standardize"):

        if processed_df.select_dtypes(exclude="number").shape[1] > 0:

            st.error("Please encode all categorical variables first.")

        elif processed_df.isnull().sum().sum() > 0:

            st.error("Please handle missing values first.")

        else:

            scaler = StandardScaler()

            scaled_data = scaler.fit_transform(processed_df)

            scaled_df = pd.DataFrame(
                scaled_data,
                columns=processed_df.columns,
                index=processed_df.index
            )

            st.session_state.scaled_df = scaled_df

            st.success("Standardization completed successfully!")

    if st.session_state.scaled_df is not None:

        st.write("Standardized Dataset:")

        st.dataframe(
            st.session_state.scaled_df.head(),
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.write("Means after standardization")
            st.dataframe(
                st.session_state.scaled_df.mean().round(3)
            )

        with col2:
            st.write("Standard deviations")
            st.dataframe(
                st.session_state.scaled_df.std().round(3)
            )

# ==========================================
# 8. CORRELATION ANALYSIS
# ==========================================

    st.divider()
    st.header("3. Correlation Analysis")

    st.markdown(
        "Analyze relationships between numerical variables "
        "using the Pearson correlation coefficient."
    )

    # ------------------------------------------
    # 3.1 CORRELATION MATRIX
    # ------------------------------------------

    st.subheader("3.1 Correlation Matrix")

    numeric_df = processed_df.select_dtypes(include="number")

    correlation_matrix = numeric_df.corr()

    st.dataframe(
        correlation_matrix.round(2),
        use_container_width=True
    )

    # ------------------------------------------
    # 3.2 CORRELATION HEATMAP
    # ------------------------------------------

    st.subheader("3.2 Correlation Heatmap")

    show_values = st.checkbox(
        "Display correlation values",
        value=True
    )

    fig, ax = plt.subplots(figsize=(14, 10))

    sns.heatmap(
        correlation_matrix,
        annot=show_values,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        vmin=-1,
        vmax=1,
        center=0,
        ax=ax
    )

    ax.set_title(
        "Correlation Matrix of Lung Cancer Dataset",
        fontsize=15
    )

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # ------------------------------------------
    # 3.3 STRONGEST CORRELATIONS
    # ------------------------------------------

    st.subheader("3.3 Strongest Correlations")

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    strongest_correlations = (
        upper_triangle.stack()
        .reset_index()
    )

    strongest_correlations.columns = [
        "Feature 1",
        "Feature 2",
        "Correlation"
    ]

    strongest_correlations["Absolute Correlation"] = (
        strongest_correlations["Correlation"].abs()
    )

    strongest_correlations = (
        strongest_correlations
        .sort_values(
            by="Absolute Correlation",
            ascending=False
        )
        .head(10)
    )

    st.dataframe(
        strongest_correlations.round(3),
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 9. PRINCIPAL COMPONENT ANALYSIS (PCA)
# ==========================================

st.header("4. Feature Extraction - PCA")

st.markdown("""
PCA reduces the dimensionality of the dataset by transforming
the original features into new uncorrelated principal components.
""")

if st.button("Apply PCA"):

    # 1. Prepare the dataset
    pca_df = df.copy()

    # Encode categorical variables
    if "GENDER" in pca_df.columns:
        pca_df["GENDER"] = pca_df["GENDER"].map({
            "M": 1,
            "F": 0,
            1: 1,
            0: 0
        })

    # Convert all features to numeric
    pca_df = pca_df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Replace missing values with column means
    pca_df = pca_df.fillna(pca_df.mean())

    # 2. Standardize the data
    X = pca_df.copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)

    cumulative_variance_ratio = np.cumsum(
        pca.explained_variance_ratio_
    )
    selected_n_components = min(
        int(np.searchsorted(
            cumulative_variance_ratio,
            PCA_VARIANCE_TARGET,
            side="left"
        ) + 1),
        len(cumulative_variance_ratio)
    )

    # Save results
    st.session_state["pca"] = pca
    st.session_state["X_pca"] = X_pca
    st.session_state["pca_columns"] = pca_df.columns.tolist()
    st.session_state["pca_n_components"] = selected_n_components
    st.session_state["pca_retained_variance"] = (
        cumulative_variance_ratio[selected_n_components - 1]
    )

    st.success("PCA applied successfully!")

# ==========================================
# 4.1 EIGENVALUES AND EXPLAINED VARIANCE
# ==========================================

if "pca" in st.session_state:

    pca = st.session_state["pca"]
    X_pca = st.session_state["X_pca"]
    columns = st.session_state["pca_columns"]

    st.subheader("4.1 Eigenvalues and Explained Variance")

    eigenvalues = pca.explained_variance_

    explained_variance = (
        pca.explained_variance_ratio_ * 100
    )

    cumulative_variance = np.cumsum(explained_variance)
    selected_n_components = st.session_state["pca_n_components"]
    retained_variance = st.session_state["pca_retained_variance"]

    pca_results = pd.DataFrame({
        "Principal Component": [
            f"PC{i+1}" for i in range(len(eigenvalues))
        ],
        "Eigenvalue": eigenvalues.round(3),
        "Explained Variance (%)": explained_variance.round(3),
        "Cumulative Variance (%)": cumulative_variance.round(3)
    })

    st.dataframe(
        pca_results,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Components for 90% variance",
            selected_n_components
        )
    with col2:
        st.metric(
            "Variance retained",
            f"{retained_variance:.2%}"
        )

    # ==========================================
    # 4.2 SCREE PLOT
    # ==========================================

    st.subheader("4.2 Scree Plot")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        range(1, len(eigenvalues) + 1),
        eigenvalues,
        marker="o"
    )

    ax.axhline(
        y=1,
        color="red",
        linestyle="--",
        label="Kaiser threshold (eigenvalue = 1)"
    )

    ax.set_title("Scree Plot - PCA")
    ax.set_xlabel("Principal Components")
    ax.set_ylabel("Eigenvalues")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "The Kaiser line is shown for reference; component selection uses "
        "the 90% cumulative-variance target."
    )

    # ==========================================
    # 4.3 PCA TRANSFORMED DATA
    # ==========================================

    st.subheader("4.3 Transformed Dataset")

    pca_columns = [
        f"PC{i+1}"
        for i in range(st.session_state["pca_n_components"])
    ]

    pca_df_result = pd.DataFrame(
        X_pca[:, :st.session_state["pca_n_components"]],
        columns=pca_columns
    )

    st.dataframe(
        pca_df_result.head(),
        use_container_width=True
    )

    # ==========================================
    # 4.4 VARIABLE LOADINGS
    # ==========================================

    st.subheader("4.4 Variable Loadings")

    st.markdown(
        "Variable loadings represent the contribution "
        "of each original feature to the principal components."
    )

    # Calculate loadings
    selected_n_components = st.session_state["pca_n_components"]
    loadings = (
        pca.components_[:selected_n_components].T *
        np.sqrt(pca.explained_variance_[:selected_n_components])
    )

    loadings_df = pd.DataFrame(
        loadings,
        index=columns,
        columns=pca_columns
    )
    # Display first five principal components
    st.write("Variable Loadings (First 5 Components)")

    st.dataframe(
        loadings_df.iloc[:, :5].round(3),
        use_container_width=True
    )

    # Heatmap
    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        loadings_df.iloc[:, :5],
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Variable Loadings - PCA")
    ax.set_xlabel("Principal Components")
    ax.set_ylabel("Original Variables")

    st.pyplot(fig)
    plt.close(fig)


    # ==========================================
    # 4.5 PCA CORRELATION CIRCLE
    # ==========================================

    st.subheader("4.5 PCA Correlation Circle")

    st.markdown(
        "The correlation circle visualizes the relationships "
        "between original variables and the first two "
        "principal components."
    )

    fig, ax = plt.subplots(figsize=(9, 9))

    # Draw the unit circle
    circle = plt.Circle(
        (0, 0),
        1,
        color="gray",
        fill=False,
        linestyle="--"
    )

    ax.add_patch(circle)

    # Draw axes
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)

    # Draw variable vectors
    for variable in loadings_df.index:

        x = loadings_df.loc[variable, "PC1"]
        y = loadings_df.loc[variable, "PC2"]

        ax.arrow(
            0, 0,
            x, y,
            color="blue",
            alpha=0.8,
            head_width=0.02,
            length_includes_head=True
        )

        ax.text(
            x * 1.08,
            y * 1.08,
            variable,
            fontsize=8,
            ha="center"
        )

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)

    ax.set_aspect("equal")

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    ax.set_title("PCA Correlation Circle (PC1 and PC2)")
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# 10. CLUSTERING ANALYSIS
# ==========================================

if "X_pca" in st.session_state:

    st.divider()
    st.header("5. Clustering Analysis")

    st.markdown("""
    Clustering is an unsupervised learning technique that
    groups observations according to their similarities.

    We will compare two algorithms:
    - K-Means
    - Hierarchical Clustering (CAH)
    """)

    # ------------------------------------------
    # 5.1 SELECT CLUSTERING PARAMETERS
    # ------------------------------------------

    st.subheader("5.1 Clustering Configuration")

    col1, col2 = st.columns(2)
    X_pca = st.session_state["X_pca"]
    cumulative_pca_variance = np.cumsum(
        st.session_state["pca"].explained_variance_ratio_
    )
    selected_n_components = st.session_state["pca_n_components"]
    component_options = list(range(2, X_pca.shape[1] + 1))
    default_component_count = min(
        max(selected_n_components, component_options[0]),
        component_options[-1]
    )

    with col1:
        n_clusters = st.selectbox(
            "Number of clusters (K)",
            options=[2, 3, 4, 5],
            index=0
        )

    with col2:
        n_components_cluster = st.selectbox(
            "PCA components for clustering",
            options=component_options,
            index=default_component_count - component_options[0],
            format_func=lambda count: (
                f"{count} components "
                f"({cumulative_pca_variance[count - 1]:.1%} variance)"
            )
        )

    st.caption(
        f"Default: {default_component_count} components to retain at least "
        f"{PCA_VARIANCE_TARGET:.0%} of the variance. The 2D plots still show "
        "only the first two components."
    )

    if st.button("Run Clustering", key="run_clustering"):

        X_cluster = X_pca[:, :n_components_cluster]

        # --------------------------------------
        # K-MEANS
        # --------------------------------------

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )

        kmeans_labels = kmeans.fit_predict(X_cluster)

        kmeans_silhouette = silhouette_score(
            X_cluster,
            kmeans_labels
        )

        # --------------------------------------
        # HIERARCHICAL CLUSTERING (CAH)
        # --------------------------------------

        cah = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward"
        )

        cah_labels = cah.fit_predict(X_cluster)

        cah_silhouette = silhouette_score(
            X_cluster,
            cah_labels
        )

        # --------------------------------------
        # SAVE RESULTS
        # --------------------------------------

        st.session_state["kmeans_labels"] = kmeans_labels
        st.session_state["cah_labels"] = cah_labels
        st.session_state["X_cluster"] = X_cluster
        st.session_state["cluster_n_components"] = n_components_cluster
        st.session_state["cluster_retained_variance"] = (
            cumulative_pca_variance[n_components_cluster - 1]
        )
        st.session_state["kmeans_silhouette"] = kmeans_silhouette
        st.session_state["cah_silhouette"] = cah_silhouette

        st.success("Clustering completed successfully!")

    # ------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------

    if "kmeans_labels" in st.session_state:

        kmeans_labels = st.session_state["kmeans_labels"]
        cah_labels = st.session_state["cah_labels"]
        X_cluster = st.session_state["X_cluster"]
        st.caption(
            f"These clustering results use "
            f"{st.session_state['cluster_n_components']} PCs "
            f"({st.session_state['cluster_retained_variance']:.2%} "
            "cumulative variance)."
        )

        # --------------------------------------
        # 5.2 K-MEANS CLUSTERING
        # --------------------------------------

        st.subheader("5.2 K-Means Clustering")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "K-Means Silhouette Score",
                f"{st.session_state['kmeans_silhouette']:.4f}"
            )

        with col2:
            st.write("Cluster Distribution")

            st.dataframe(
                pd.Series(kmeans_labels)
                .value_counts()
                .sort_index()
                .rename("Observations")
            )

        fig, ax = plt.subplots(figsize=(9, 6))

        sns.scatterplot(
            x=X_cluster[:, 0],
            y=X_cluster[:, 1],
            hue=kmeans_labels,
            palette="Set1",
            s=60,
            ax=ax
        )

        ax.set_title("K-Means Clustering")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.legend(title="Cluster")
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        # --------------------------------------
        # 5.3 HIERARCHICAL CLUSTERING
        # --------------------------------------

        st.subheader("5.3 Hierarchical Clustering (CAH)")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "CAH Silhouette Score",
                f"{st.session_state['cah_silhouette']:.4f}"
            )

        with col2:
            st.write("Cluster Distribution")

            st.dataframe(
                pd.Series(cah_labels)
                .value_counts()
                .sort_index()
                .rename("Observations")
            )

        fig, ax = plt.subplots(figsize=(9, 6))

        sns.scatterplot(
            x=X_cluster[:, 0],
            y=X_cluster[:, 1],
            hue=cah_labels,
            palette="Set1",
            s=60,
            ax=ax
        )

        ax.set_title("Hierarchical Clustering (CAH)")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.legend(title="Cluster")
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        # --------------------------------------
        # 5.4 DENDROGRAM
        # --------------------------------------

        st.subheader("5.4 Hierarchical Clustering Dendrogram")

        st.markdown(
            "The dendrogram illustrates how observations "
            "are progressively grouped using Ward's method."
        )

        # Use a sample for a readable visualization
        sample_size = min(40, len(X_cluster))

        Z = linkage(
            X_cluster[:sample_size],
            method="ward"
        )

        fig, ax = plt.subplots(figsize=(12, 6))

        dendrogram(
            Z,
            ax=ax,
            leaf_rotation=90,
            leaf_font_size=8
        )

        ax.set_title("Hierarchical Clustering Dendrogram (Ward)")
        ax.set_xlabel("Observations")
        ax.set_ylabel("Euclidean Distance")
        ax.grid(alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"Dendrogram visualization uses the first "
            f"{sample_size} observations only."
        )

        # --------------------------------------
        # 5.5 ALGORITHM COMPARISON
        # --------------------------------------

        st.subheader("5.5 Algorithm Comparison")

        ari = adjusted_rand_score(
            kmeans_labels,
            cah_labels
        )

        comparison_df = pd.DataFrame({
            "Algorithm": ["K-Means", "CAH"],
            "Silhouette Score": [
                st.session_state["kmeans_silhouette"],
                st.session_state["cah_silhouette"]
            ]
        })

        st.dataframe(
            comparison_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Adjusted Rand Index (ARI)",
            f"{ari:.4f}"
        )

        # Cluster assignment comparison
        st.write("Cluster Assignment Comparison")

        comparison_matrix = pd.crosstab(
            pd.Series(kmeans_labels, name="K-Means"),
            pd.Series(cah_labels, name="CAH")
        )

        st.dataframe(comparison_matrix)

        # --------------------------------------
        # 5.6 CLUSTER PROFILES
        # --------------------------------------

        st.subheader("5.6 Cluster Profiles")

        profile_df = processed_df.copy()

        if "GENDER" in profile_df.columns:
            profile_df["GENDER"] = profile_df["GENDER"].map({
                "M": 1,
                "F": 0
            }).fillna(profile_df["GENDER"])

        profile_df = profile_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        profile_df = profile_df.select_dtypes(
            include="number"
        )

        profile_df["KMeans_Cluster"] = kmeans_labels

        cluster_profiles = (
            profile_df
            .groupby("KMeans_Cluster")
            .mean()
        )

        st.write("K-Means Cluster Profiles")

        st.dataframe(
            cluster_profiles.round(3),
            use_container_width=True
        )

# ==========================================
# 6. RESULTS INTERPRETATION
# ==========================================

st.divider()
st.header("6. Results Interpretation")

st.markdown("""
This section provides an interpretation of the results
obtained from PCA and clustering algorithms.
""")

# ------------------------------------------
# 6.1 PCA INTERPRETATION
# ------------------------------------------

st.subheader("6.1 Principal Component Analysis")

if "pca" in st.session_state:

    pca_model = st.session_state["pca"]

    retained = st.session_state["pca_n_components"]
    retained_variance = st.session_state["pca_retained_variance"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Components for 90% variance",
            retained
        )

    with col2:
        st.metric(
            "Variance retained",
            f"{retained_variance:.2%}"
        )

    st.markdown(f"""
    **Interpretation:**

    The PCA retains the first {retained} components, which explain
    {retained_variance:.2%} of the total variance. This is the smallest
    component count that reaches the {PCA_VARIANCE_TARGET:.0%} target.
    """)

else:
    st.info("Apply PCA first to display its interpretation.")


# ------------------------------------------
# 6.2 CLUSTERING INTERPRETATION
# ------------------------------------------

st.subheader("6.2 Clustering Interpretation")

if "kmeans_labels" in locals() and "cah_labels" in locals():

    kmeans_counts = pd.Series(kmeans_labels).value_counts().sort_index()
    cah_counts = pd.Series(cah_labels).value_counts().sort_index()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**K-Means Distribution**")
        st.dataframe(
            kmeans_counts.rename("Observations"),
            use_container_width=True
        )

    with col2:
        st.markdown("**CAH Distribution**")
        st.dataframe(
            cah_counts.rename("Observations"),
            use_container_width=True
        )

    st.markdown("""
    **Interpretation:**

    K-Means and CAH divide the dataset into two groups.

    The distribution indicates how observations are
    allocated between the resulting clusters.

    Differences in cluster sizes suggest that the two
    algorithms organize the observations differently.
    """)

else:
    st.info("Run the clustering algorithms first.")


# ------------------------------------------
# 6.3 ALGORITHM COMPARISON
# ------------------------------------------

st.subheader("6.3 Algorithm Comparison")

if "kmeans_labels" in locals() and "cah_labels" in locals():

    from sklearn.metrics import adjusted_rand_score

    kmeans_silhouette = st.session_state["kmeans_silhouette"]
    cah_silhouette = st.session_state["cah_silhouette"]

    ari_value = adjusted_rand_score(
        kmeans_labels,
        cah_labels
    )

    comparison_df = pd.DataFrame({
        "Algorithm": ["K-Means", "CAH"],
        "Silhouette Score": [
            kmeans_silhouette,
            cah_silhouette
        ]
    })

    st.dataframe(
        comparison_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "Adjusted Rand Index (ARI)",
        f"{ari_value:.4f}"
    )

    if kmeans_silhouette > cah_silhouette:
        best_algorithm = "K-Means"
    elif cah_silhouette > kmeans_silhouette:
        best_algorithm = "CAH"
    else:
        best_algorithm = "Both algorithms have equal scores"

    st.markdown(f"""
    **Interpretation:**

    - Best Silhouette Score: **{best_algorithm}**
    - ARI: **{ari_value:.4f}**

    The Silhouette Score evaluates how well observations
    fit within their assigned clusters compared with
    other clusters.

    ARI measures the agreement between the two
    clustering assignments.
    """)

else:
    st.info("Clustering results are required for comparison.")



# ==========================================
# 7. DATASET EXPORT
# ==========================================

st.header("7. Dataset Export")

st.markdown(
    """
    Export the original dataset for external use
    and further analysis.
    """
)

# ------------------------------------------
# 7.1 Excel Export
# ------------------------------------------

st.subheader("7.1 Export as Excel")

excel_buffer = BytesIO()

with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
    df.to_excel(
        writer,
        sheet_name="Original Dataset",
        index=False
    )

excel_buffer.seek(0)

st.download_button(
    label="Download Excel Dataset",
    data=excel_buffer,
    file_name="lung_cancer_dataset.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

# ------------------------------------------
# 7.2 CSV Export
# ------------------------------------------

st.subheader("7.2 Export as CSV")

csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download CSV Dataset",
    data=csv_data,
    file_name="lung_cancer_dataset.csv",
    mime="text/csv"
)

st.success("Dataset export is ready!")

# ==========================================
# 8. PROJECT CONCLUSION
# ==========================================

st.header("8. Project Conclusion")

st.markdown("""
### Conclusion

This project applies data mining techniques to a
medical dataset containing lung cancer-related
characteristics.

The main objectives were:

- Explore and understand the dataset.
- Handle missing values.
- Encode categorical variables.
- Standardize numerical features.
- Analyze correlations between variables.
- Reduce dimensionality using PCA.
- Identify groups of similar observations using
  K-Means and Hierarchical Clustering.
- Compare the clustering algorithms.

### Methodological Limitations

The provided dataset does not contain an explicit
diagnosis or target variable.

Consequently, clustering results represent groups
of similar observations and should not be interpreted
as confirmed healthy or cancer-positive patients.

The application is an exploratory data analysis and
decision-support tool, not a medical diagnostic system.
""")

st.info(
    "All results should be interpreted within the "
    "limitations of the provided dataset."
)
