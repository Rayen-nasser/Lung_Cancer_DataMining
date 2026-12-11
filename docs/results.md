# Results and interpretation

Using the minimum number of components that reaches 90% cumulative variance
(12 PCs, retaining 93.02%), the notebook analysis reports:

| Algorithm | Silhouette score | Cluster sizes |
|---|---:|---:|
| K-Means | 0.1449 | 128, 181 |
| Hierarchical clustering (CAH, Ward linkage) | 0.1360 | 184, 125 |

The silhouette scores before and after PCA, with each algorithm fitted
independently in each feature space, are:

| Algorithm | Before PCA | After PCA | Relative change |
|---|---:|---:|---:|
| K-Means | 0.1358 | 0.1449 | +6.66% |
| CAH (Ward linkage) | 0.1259 | 0.1360 | +8.02% |

Relative change is calculated as `(score_after - score_before) / score_before`.
The positive changes indicate a modest increase in silhouette score for this
run; they do not prove that the clusters are meaningful.

The notebook shows the pre-PCA K-Means and CAH charts before the PCA analysis.
The models use all 15 standardized features; their 2D scatter plots display
only `AGE` and `SMOKING`, and the CAH dendrogram uses all 15 features. The
scatter plots are therefore projections, not the full clustering space.

The post-PCA cluster scatter plots use the first two PCs, which explain 32.02%
of the variance; clustering metrics use all 12 retained components. The
K-Means score is slightly higher in this run. Both silhouette scores remain
low, suggesting weak separation under this representation and configuration.
The scores are modestly higher than the earlier full-feature baseline, but
this alone does not establish that the clusters are meaningful.

For their post-PCA results, the app and notebook use the same 90%-variance PCA
representation by default. The app allows selecting another component count;
its scores will differ if that setting or other clustering parameters change.
Adjusted Rand Index between the two default cluster assignments is 0.3558.

## Saved figures

The static clustering figures below show the post-PCA results. The notebook
also contains pre-PCA charts in its clustering section before PCA.

### Clustering algorithm comparison

![Saved comparison of K-Means and CAH silhouette scores](../results/figures/Comparison%20of%20Clustering%20Algorithms.png)

### Other analysis figures

- [Age distribution](../results/figures/Age%20Distribution%20of%20Patients.png)
- [Gender distribution](../results/figures/Gender%20Distribution.png)
- [Correlation matrix](../results/figures/Correlation%20Matrix%20of%20Lung%20Cancer%20Dataset.png)
- [PCA scree plot](../results/figures/Scree%20Plot%20-%20PCA.png)
- [PCA variable loadings](../results/figures/Variable%20Loadings%20-%20PCA.png)
- [PCA correlation circle](../results/figures/PCA%20Correlation%20Circle%20%28PC1%20and%20PC2%29.png)
- [K-Means clusters](../results/figures/K-Means%20Clustering%20%28K%3D2%29.png)
- [K-Means cluster profiles](../results/figures/K-Means%20Cluster%20Profiles.png)
- [Hierarchical clustering](../results/figures/Hierarchical%20Clustering%20%28CAH%29.png)
- [Ward dendrogram](../results/figures/Hierarchical%20Clustering%20Dendrogram%20%28Ward%29.png)

The notebook includes additional analysis code. Run it with an authorized
local copy of the dataset to regenerate its charts and tables.

## Clinical and analytical caveats

These are exploratory results, not a validated predictive model. The project
does not establish causation, measure diagnostic performance, or validate
clusters against a clinical outcome.

### Data quality limitations

Inspection of the bundled raw CSV found:

- **33 exact duplicate rows** among 309 records. The notebook reports these
  duplicates but does not remove them before its clustering analysis. Repeated
  rows therefore receive additional weight and may affect the PCA and cluster
  results. Confirm whether they are repeated observations or accidental
  duplicates before deciding whether to remove them.
- **Three missing numeric values:** two in `SMOKING` and one in
  `CHRONIC DISEASE`. The notebook replaces numeric missing values with the
  corresponding column mean. This permits analysis but introduces imputed
  values; the effect of this choice has not been tested against alternatives.
- **Undocumented codes:** the symptom and behavior fields use values `1` and
  `2`, but the repository has no codebook explaining what those values mean.
  Their interpretation and any conclusions based on their correlations or
  loadings should be checked against the data source.
- **Unknown provenance:** the dataset's source, collection method, population,
  and license are not documented in the repository.

These limitations reduce confidence in interpretation. Before presenting
strong conclusions, verify the codebook and provenance, and compare results
with and without confirmed accidental duplicates and with a documented
missing-value strategy. Do not use these results for medical decisions.
