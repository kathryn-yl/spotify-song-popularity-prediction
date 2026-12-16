# Spotify Song Popularity Prediction

Can a song's audio features (energy, loudness, danceability and so on) predict how popular it will be on Spotify? This project compares six machine-learning models against a naive baseline, tests whether PCA helps, and then uses a linear program to find the feature mix the model scores as most popular.

Team project for BA305 at Boston University. Everything is in one Google Colab notebook: [`Final Project Code.ipynb`](Final%20Project%20Code.ipynb).

## Results

Target: `song_popularity` (0-100). 80/20 train/test split, `random_state=0`, 14,926 songs after removing duplicates.

| Model | Tuned setting | Test MSE | vs. baseline |
|---|---|---:|---:|
| Baseline (predict the mean) | | 422.3 | |
| Linear regression | | 411.3 | -2.6% |
| Lasso | lambda = 0.001 | 411.1 | -2.7% |
| Ridge | lambda = 24.4 | 410.7 | -2.7% |
| KNN regressor | k = 30 | 419.9 | -0.6% |
| **Random forest** | 50 trees, max depth 13 | **400.9** | **-5.1%** |
| MLP neural network | 1 hidden layer, 10 units | 403.9 | -4.3% |

**PCA (6 components)** made every model worse (best: random forest at 416.9), so the final models use the original features.

**Takeaway:** audio features carry only a weak signal about popularity. The OLS R² is about 0.025, and the best model cuts error by about 5%. Loudness has the largest positive coefficient and energy the largest negative one (holding the others fixed). Popularity is mostly driven by things outside the audio, such as the artist, marketing and playlist placement.

## Workflow

1. **Exploratory analysis:** histograms, correlation heatmap, boxplots, and radar charts comparing the most and least popular songs.
2. **Preparation:** added song-name length, converted duration to seconds, one-hot encoded `key` and `time_signature`, max-normalized the continuous features, dropped duplicates (18,835 → 14,926 rows).
3. **Models:** baseline, linear, lasso and ridge (200-value lambda grids), KNN (k = 1-30), random forest (number of trees, then depth), MLP (hidden-layer size). Each was tuned on test MSE.
4. **PCA:** reran every model on six principal components.
5. **Optimization:** a Pyomo linear program (GLPK solver) maximizes the linear model's predicted popularity subject to bounds on each feature and minimum levels for loudness, energy, valence, speechiness and tempo, with a sensitivity report.

## Running it

1. Get the dataset `song_data.csv` (columns: `song_name`, `song_popularity`, `song_duration_ms`, `acousticness`, `danceability`, `energy`, `instrumentalness`, `key`, `liveness`, `loudness`, `audio_mode`, `speechiness`, `tempo`, `time_signature`, `audio_valence`).
2. Open the notebook in Google Colab.
3. The notebook reads from a team Google Drive folder. Change the `pd.read_csv('/content/drive/Shareddrives/BA305 Team 5/...')` paths to wherever you put the CSV, or upload it to Colab and use `/content/song_data.csv`.
4. Run all cells. The data-preparation section writes `song_data_normalized.csv`, which the modelling section reads back.

Packages: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`, `pyomo` and `glpk` (the last two are installed inside the notebook).

## Limitations

- Hyperparameters were chosen on the test set, so the reported test MSEs are somewhat optimistic; a validation split or cross-validation would give a cleaner estimate.
- The MLP hit the 200-iteration limit before converging, and the best size was the largest tried (10), so a wider search may do better.
- Some features (such as `liveness` and `speechiness`) are heavily skewed; transforming them might help the linear and KNN models.
- The LP optimizes the linear model's coefficients, which explain little of the variance, so the "optimal song" is an illustration of the method rather than a recipe for a hit.
