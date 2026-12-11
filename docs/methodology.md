# Methodology

## Project workflow

The project has two ways to explore the data:

1. The Streamlit app (`app.py`) provides an interactive workflow for loading a
   CSV, inspecting and preprocessing it, viewing plots, running PCA and
   clustering, and exporting the original dataset.
2. The Jupyter notebook
   (`src/notebooks/01_data_exploration.ipynb`) records a step-by-step analysis
   and contains saved outputs from the bundled dataset. Re-run the notebook to
   regenerate outputs after changing the data or analysis.

The app and notebook use the same PCA selection rule and default clustering
representation. The app allows choosing a different component count, so its
results only match the notebook when the same count and settings are used.

## Data preparation

The bundled CSV contains 309 rows and 15 columns. The raw file has three
missing numeric cells: two in `SMOKING` and one in `CHRONIC DISEASE`. The
notebook fills numeric missing values with the corresponding column mean.
The app offers missing-value handling as an interactive preprocessing step;
its PCA workflow also fills numeric missing values with column means.

For PCA, the notebook maps `GENDER` to numeric values (`M` = 1, `F` = 0),
fills missing numeric values with column means, and standardizes the features.
The app's PCA workflow uses the same gender mapping, imputation strategy, and
standardization.

The raw dataset contains 33 exact duplicate rows. The notebook reports this
count but does not remove those rows in its documented cleaning and clustering
steps. Results therefore include the repeated records.

## Correlation analysis

The project calculates correlations and visualizes them with a heatmap.
Interpret correlations as associations, not causes. Since the dataset uses
numeric codes for several symptom and behavior fields, correlations involving
those fields depend on the coding scheme; consult the original data codebook
before assigning meaning to the signs or magnitudes.

## PCA

PCA is run on standardized numeric features to transform them into
uncorrelated components. Both workflows retain the smallest number of
components that reaches **90% cumulative explained variance**. For the
bundled dataset this retains 12 of 15 components (93.02%); the first 11
explain 89.53%. The first two components explain 32.02%, so 2D plots are
visualizations only and do not represent all information used by clustering.

The app displays explained variance, component loadings, a scree plot, and a
correlation circle. PCA is a dimensionality reduction and visualization
technique; it does not produce a diagnosis.

## Clustering and comparison

The project compares:

- **K-Means**, configured with a fixed random seed and 10 initializations.
- **Hierarchical agglomerative clustering (CAH)** using Ward linkage.

For the main post-PCA results, both workflows cluster the retained PCA
representation (12 components by default) and use two clusters for the
documented comparison. The app allows the number of components to be changed
and displays the cumulative variance for each choice. The post-PCA scatter
plots show only the first two components, while silhouette scores are
calculated on the full selected representation.

Both workflows report silhouette scores. The app also reports the Adjusted
Rand Index (ARI), which measures agreement between the two cluster
assignments. Cluster labels are arbitrary identifiers and do not correspond to
health status.

The notebook also compares silhouette scores before PCA (all standardized
features) and after PCA (the retained components). Each algorithm is fitted
independently in each feature space. The relative score change is
`(score_after - score_before) / score_before`; it describes this run only and
is not a statistical significance test.

The notebook now displays the pre-PCA K-Means and CAH results before the PCA
section. Those models and their silhouette scores use all 15 standardized
features. Their scatter plots show only `AGE` and `SMOKING`, while the Ward
dendrogram uses the full feature set; the 2D plots are visual projections and
do not show every dimension used by the clustering algorithms.

## Reproducibility

Install the packages in `requirements.txt` with Python 3.10, then start the
app from the repository root with `streamlit run app.py`. For the notebook,
use a working directory of `src/notebooks` so its relative dataset path
resolves correctly. The notebook requires an authorized local copy of the
dataset. Results may differ if the data, dependencies, or analysis code
changes.
