# Methodology

## Project workflow

The project has two ways to explore the data:

1. The Streamlit app (`app.py`) provides an interactive workflow for loading a
   CSV, inspecting and preprocessing it, viewing plots, running PCA and
   clustering, and exporting the original dataset.
2. The Jupyter notebook
   (`src/notebooks/01_data_exploration.ipynb`) records a step-by-step analysis.
   Cell outputs are cleared in the public copy to avoid distributing embedded
   sample records; rerun the notebook to regenerate them.

The two workflows are related, but they do not perform every step in exactly
the same way. Treat their results as separate analyses unless their
preprocessing and clustering inputs have been aligned.

## Data preparation

The bundled CSV contains 309 rows and 15 columns. The raw file has three
missing numeric cells: two in `SMOKING` and one in `CHRONIC DISEASE`. The
notebook fills numeric missing values with the corresponding column mean.
The app offers missing-value handling as an interactive preprocessing step;
its PCA workflow also fills numeric missing values with column means.

The notebook converts categorical columns to indicator columns with
`pandas.get_dummies(..., drop_first=True)` in its clustering preparation, then
standardizes the resulting features with `StandardScaler`. The app's PCA
workflow maps `GENDER` to numeric values (`M` = 1, `F` = 0), converts features
to numeric, fills missing values with column means, and standardizes them.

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
uncorrelated components. The app displays explained variance, component
loadings, a scree plot, and a correlation circle. PCA is a dimensionality
reduction and visualization technique; it does not produce a diagnosis.

## Clustering and comparison

The project compares:

- **K-Means**, configured with a fixed random seed and 10 initializations.
- **Hierarchical agglomerative clustering (CAH)** using Ward linkage.

The notebook evaluates these algorithms on the standardized encoded feature
matrix. It uses two clusters for its reported comparison; a two-component PCA
projection is used for visualization. The app first runs PCA and clusters the
selected leading components (two components by default). These different
inputs mean that the app's scores should not be treated as a direct rerun of
the notebook's scores.

Both workflows report silhouette scores. The app also reports the Adjusted
Rand Index (ARI), which measures agreement between the two cluster
assignments. Cluster labels are arbitrary identifiers and do not correspond to
health status.

## Reproducibility

Install the packages in `requirements.txt` with Python 3.10, then start the
app from the repository root with `streamlit run app.py`. For the notebook,
use a working directory of `src/notebooks` so its relative dataset path
resolves correctly. The notebook requires an authorized local copy of the
dataset. Results may differ if the data, dependencies, or analysis code
changes.
