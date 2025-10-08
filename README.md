# KMeans Clustering on Spotify Tracks

This repository contains an exploratory notebook that demonstrates using KMeans clustering and cosine similarity to find similar songs from a Spotify tracks dataset. The project loads Spotify track features, performs feature engineering (including PCA), clusters songs with KMeans, and visualizes cluster and similarity results.

## Contents

- `ML_PROJECT_T1.ipynb` - Main Jupyter notebook with the full analysis and visualizations.
- `requirements.txt` - Minimal Python dependencies inferred from the notebook.

## Project Overview

The notebook performs the following high-level steps:

1. Load the Spotify dataset (`SpotifyFeatures.csv`).
2. Basic EDA and filtering (keeps songs with popularity >= 60).
3. One-hot encode categorical features and aggregate by artist/track identifiers.
4. Apply PCA to high-dimensional numeric features and keep a small number of components.
5. Normalize features to [0, 1].
6. Use the Elbow method to choose the number of clusters, fit KMeans, and assign cluster labels.
7. For a selected song index, compute cosine similarity within its cluster to find most-similar tracks.
8. Produce visualizations: distribution histograms, pairplots, marginal KDE + scatter plots, and genre share bars for the cluster.

## Data

Expected input file: `SpotifyFeatures.csv` placed in the repository root (or adjust the path in the notebook). The notebook originally referenced a Kaggle dataset (zaheenhamidani/ultimate-spotify-tracks-db) and a `SpotifyFeatures.csv` file.

If you don't have the file locally, download it from Kaggle (dataset: zaheenhamidani/ultimate-spotify-tracks-db) or place the CSV where the notebook expects it.

## How to run

1. Create a Python environment (recommended: venv or conda) and install dependencies.

```bash
# macOS / zsh example using venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Start Jupyter Notebook / Lab and open `ML_PROJECT_T1.ipynb`:

```bash
jupyter lab
# or
jupyter notebook
```

3. Run the notebook cells in order. Important notes from the notebook:

- There is a cell that uses `kagglehub` to import a Kaggle dataset; if you are not running in Kaggle, skip or remove that cell and place `SpotifyFeatures.csv` in the working directory.
- The notebook mounts Google Drive via `google.colab.drive.mount` in one cell — this is only relevant when running on Google Colab; you can skip it locally.

## Key Functions and Implementation Details

- preprocess_with_pca(df, id_cols, num_components=2):
  - One-hot encodes categorical features (excluding id cols).
  - Aggregates rows by id columns using max() to handle duplicates.
  - Applies PCA on a subset of numeric features and appends PCA components to the first 11 meta columns.
  - Normalizes all returned features to the [0,1] range.

- The notebook computes Within-Cluster-Sum-of-Squares (WCSS) for k in 1..30 and visualizes the Elbow plot to help pick the number of clusters.

- After clustering, the notebook computes cosine distance (via scipy.spatial.distance.cosine) to find the most similar songs within the same cluster as a selected target song.

## Visualizations

The notebook contains several visualization blocks that demonstrate data distributions, PCA pairplots, cluster distributions, and per-cluster similarity visualizations including marginal KDEs and genre composition bars.

## Reproducibility notes & assumptions

- The notebook assumes an input CSV `SpotifyFeatures.csv` with the columns used in the analysis (popularity, acousticness, loudness, danceability, energy, tempo, valence, and many others plus artist_name, track_name, track_id, genre columns).
- We inferred required packages from imported modules inside the notebook. See `requirements.txt` for the minimal set.
- Some notebook cells are specific to Kaggle or Google Colab (dataset import and Drive mounting). When running locally, skip or adapt those cells.

## Suggested improvements / next steps

- Convert the analysis to modular Python scripts (data preprocessing, feature engineering, clustering, similarity) so the components can be reused and unit tested.
- Add CLI or small web UI to query similar songs by track id or name.
- Save intermediate artifacts (preprocessed dataset, PCA transformer, KMeans model) to disk (pickle or joblib) for faster repeatability.
- Add unit tests for preprocessing and similarity functions.

## License

This repository contains educational/demo code. Add a LICENSE file if you wish to set an explicit license.

## Contact

If you want help extending this project (packaging, testing, or adding deployment), open an issue or contact the repository owner.
