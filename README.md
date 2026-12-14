# Lung Cancer Data Mining

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://lungcancerdatamining-2ubf5tlxfpwdumtshknk6x.streamlit.app/)

**▶ Live demo:** https://lungcancerdatamining-2ubf5tlxfpwdumtshknk6x.streamlit.app/

An educational project for exploring a lung-cancer-related dataset with a
Streamlit application and a Jupyter notebook. It includes dataset inspection,
preprocessing, correlation analysis, principal component analysis (PCA), and
unsupervised clustering.

> **Important:** This project is for exploratory and educational use only. The
> dataset has no diagnosis or target column. Its clusters do not identify
> cancer status and must not be used for diagnosis, treatment, or clinical
> decisions.

## Features

- Inspect the bundled CSV or upload another CSV in the app.
- Review dataset structure, missing values, and duplicate rows.
- Explore correlation and PCA visualizations.
- Retain the fewest PCA components needed to explain at least 90% of variance.
- Compare K-Means and hierarchical agglomerative clustering (CAH).
- Export the original data as CSV or Excel.

## Quick start

Use Python 3.10+ and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

Start the Streamlit app from the project root:

```bash
streamlit run app.py
```

The app loads `data/cancer_des_poumons.csv` by default. Alternatively, upload a
CSV using the sidebar. The dataset is included in this repository; its original
source citation and license are not documented, so verify them before further
redistribution.

## Analysis notebook

Open [the notebook](src/notebooks/01_data_exploration.ipynb) in VS Code or
Jupyter and select the environment where the project requirements are
installed. Its data-loading cell uses the relative path
`../../data/cancer_des_poumons.csv`; run the notebook with its working
directory set to `src/notebooks`.

The notebook and app use the same preprocessing and 90%-variance PCA default
for clustering. The app allows selecting another number of components, so
compare scores only when the component count and clustering settings match.
See [the methodology](docs/methodology.md) for details.

## Repository layout

```text
app.py                         Streamlit application
data/                          Bundled CSV dataset
docs/                          Project documentation
presentation/                  Project presentation
requirements.txt               Pinned Python dependencies
results/figures/               Exported analysis figures
src/notebooks/                 Jupyter analysis notebook
```

## Documentation

- [Methodology and application workflow](docs/methodology.md)
- [Dataset dictionary and caveats](docs/data-dictionary.md)
- [Results and interpretation](docs/results.md)

## Data provenance

The repository does not currently document the dataset's original source or
provide a data license/codebook. Confirm those before redistributing the data
or interpreting the encoded values.
