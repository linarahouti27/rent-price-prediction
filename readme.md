# Rent Price Prediction in Morocco

![Tests](https://github.com/linarahouti27/rent-price-prediction/actions/workflows/tests.yml/badge.svg)

This project predicts the monthly rent (in MAD) of a housing unit in five Moroccan cities: Rabat, Casablanca, Marrakech, Tanger and Agadir. The data comes from listings collected on **Avito** and **Mubawab**. The project covers the full chain: data collection, cleaning, modeling, experiment tracking, and serving the model through an API and a web interface.

It was carried out as part of the first-year summer internship at HCP.

---

## Table of Contents

- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage)
- [Tests](#tests)
- [Methodology](#methodology)
- [MLOps Tooling](#mlops-tooling)
- [Known Limitations](#known-limitations)

---

## Results

Metrics are computed on the test set (about 20% of listings).

| Model | RMSE (MAD) | MAE (MAD) | R² |
|---|---:|---:|---:|
| Ridge / Lasso / ElasticNet | ≈ 4,850 – 4,930 | ≈ 3,000 | ≈ 0.70 |
| **Random Forest** | **3,807.0** | **2,432.6** | **0.8015** |
| XGBoost | 3,847.8 | 2,458.8 | 0.7972 |

Random Forest and XGBoost perform equivalently. The gap between them is within noise. Linear models plateau around R² = 0.70. They are kept in `src/models/train.py` for comparison, but the training flow only runs Random Forest and XGBoost.

---

## Project Structure

```text
rent-price-prediction/
├── .github/
│   └── workflows/
│       └── tests.yml             # CI: ruff + pytest on every push
├── .dvc/
│   └── config                    # DVC remote configuration (DagsHub URL, no credentials)
├── api/
│   └── main.py                   # FastAPI app (/predict, /health)
├── ui/
│   ├── app.py                    # Streamlit interface
│   └── assets/logo.png
├── data/
│   └── raw.dvc                   # DVC pointer to data/raw/ (not tracked by Git)
├── model/                        # Exported production model, for Docker (not tracked by Git)
├── src/
│   ├── data/
│   │   ├── loading.py            # Loading JSON files
│   │   ├── splitting.py          # Train/test split by URL hash
│   │   └── cleaning.py           # Missing values, dtypes, house type, sanity filters
│   ├── features/
│   │   ├── constants.py          # CITY_MAP, DISTRICT_MAP
│   │   ├── transformers.py       # Custom scikit-learn transformers
│   │   └── pipeline.py           # Cleaning pipeline and preprocessor
│   ├── models/
│   │   ├── train.py              # Training and hyperparameter search
│   │   ├── evaluate.py           # Metrics and plots
│   │   └── inference_pipeline.py # MLflow pyfunc model (preprocessing + model)
│   └── scraping/
│       ├── constants.py          # HTTP headers
│       ├── avito.py
│       └── mubawab.py
├── tests/
│   ├── test_data.py              # Cleaning and train/test split
│   ├── test_features.py          # Custom transformers, including KFoldTargetEncoder
│   └── test_scraping.py          # Price parsing
├── .dockerignore                 # Files excluded from the Docker image
├── Dockerfile                    # Docker image of the API
├── main.py                       # Prefect training flow
├── scrape.py                     # Data collection script
├── pytest.ini                    # pytest configuration
├── requirements.txt              # Project dependencies
├── requirements-dev.txt          # Development tools (pytest, ruff)
└── requirements-api.txt          # Dependencies of the API image
```

---

## Installation

Requirement: Python 3.12.

```bash
git clone https://github.com/linarahouti27/rent-price-prediction.git
cd rent-price-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -r requirements-dev.txt   # only needed to run the tests and the linter
```

---

## Data

Raw data is not versioned by Git. It is tracked by **DVC**, and the files are stored on **DagsHub**.

Git only contains a small pointer file, `data/raw.dvc`. It records which version of the data goes with each commit. The address of the storage is in `.dvc/config`.

### Download the data

1. Get access to the DagsHub repository.
2. Create a token on DagsHub: green **Remote** button → **Data** → **DVC** tab.
3. Set up your credentials and download the data:

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <your-dagshub-username>
dvc remote modify origin --local password <your-dagshub-token>

dvc pull
```

The `--local` option saves the credentials in `.dvc/config.local`, which is ignored by Git. **The token must never be committed.** This setup has to be done once per machine (or per Codespace).

After `dvc pull`, the data is organized as follows:

```text
data/raw/avito/      # one JSON file of listings per city
data/raw/mubawab/    # one JSON file of listings per city
```

### Update the data

After collecting new data, a new version is saved in two steps: DVC uploads the files, Git records the new pointer.

```bash
dvc add data/raw
dvc push
git add data/raw.dvc
git commit -m "Update raw data"
git push
```

### Collect the data again

The data can also be collected again with `python scrape.py`. This step is slow and depends on the availability of the websites. TODO: if `scrape.py` still writes its files directly into `data/raw/`, explain here how to move them into `avito/` and `mubawab/`.

---

## Usage

### 1. Train the models

```bash
python main.py
```

The flow runs the following steps: load → split → filter → preprocess → Random Forest → XGBoost → evaluate. Each model is logged as an MLflow run in the `rent-price-prediction` experiment.

To keep the Prefect run history, start a dedicated server in a second terminal:

```bash
prefect server start
```

On GitHub Codespaces, first run:

```bash
export PREFECT_UI_API_URL="https://${CODESPACE_NAME}-4200.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}/api"
```

### 2. Review results and publish a model

```bash
mlflow ui
```

In the MLflow interface:

1. register the chosen model under the name `RentPriceModel`;
2. assign the `production` alias to the desired version.

This step is manual. The API loads the model `models:/RentPriceModel@production`.

### 3. Start the API

```bash
uvicorn api.main:app --reload --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "city": "Rabat",
        "district": "Agdal",
        "house_type": "appartement",
        "number_of_bedrooms": 2,
        "number_of_bathrooms": 1,
        "house_size": 85
      }'
```

Response (illustrative value):

```json
{ "predicted_price_mad": 7500.0 }
```

Interactive documentation is available at `http://localhost:8000/docs`. The `/health` endpoint reports whether the model is loaded.

### 4. Start the interface

```bash
streamlit run ui/app.py
```

The interface sends the form to the API and displays the predicted rent. The API must be running first.

### 5. Run the API with Docker

The API can also run in a Docker container, with no need to install Python or the libraries.

First, export the production model from MLflow into a `model/` folder:

```bash
python -c "import mlflow; mlflow.artifacts.download_artifacts(artifact_uri='models:/RentPriceModel@production', dst_path='model')"
```

Then build the image and start the container:

```bash
docker build -t rent-api .
docker run -p 8000:8000 rent-api
```

The API is then available at `http://localhost:8000/docs`, as before.

The library versions in `requirements-api.txt` must match `model/requirements.txt`.

---

## Tests

Unit tests cover the cleaning functions, the custom transformers (including the leakage protection of `KFoldTargetEncoder`) and price parsing:

```bash
pytest -v
```

They run automatically on every push with GitHub Actions, along with `ruff` (linting).

---

## Methodology

### Data collection

Collection runs in two phases for each source. The first gathers listing links. The second extracts the details of each listing: price, city, district, bedrooms, bathrooms and size. Requests are parallelized (`ThreadPoolExecutor`) and spaced by random delays. Incomplete Mubawab listings are logged in one file per city rather than silently dropped.

### Cleaning

- Rows missing required numeric fields are dropped.
- The property type (villa, studio, appartement) is derived from the listing URL.
- Data types are coerced.
- The train/test split is **based on a hash of the listing URL**. The split stays identical across runs.
- Sanity filters are computed **on the training set only**, then applied to both sets: percentiles on size and price, caps on bedrooms and bathrooms, and a size-per-bedroom ratio. This avoids data leakage.

### Preprocessing

scikit-learn-compatible transformers are chained in a `Pipeline`:

| Transformer | Role |
|---|---|
| `TextNormalizer` | Normalizes city and district text (lowercase, accents removed) |
| `DistrictMapper` | Fills missing districts and maps them to a canonical form |
| `RareDistrictBucketer` | Groups infrequent districts |
| `KFoldTargetEncoder` | Out-of-fold target encoding of the district, to avoid leakage |

A `ColumnTransformer` then applies one-hot encoding (`drop='first'`) to city and property type, a `log1p` transform to size, and standard scaling to numeric features. For linear models, the target is also log-transformed (`np.log`, inverted with `np.exp`).

### Modeling

- **Linear models** (Ridge, Lasso, ElasticNet): randomized search with 10-fold cross-validation.
- **Random Forest**: `RandomizedSearchCV` over 100 combinations, 5-fold cross-validation.
- **XGBoost**: two-stage search. The learning rate and the number of trees are coupled. They are therefore fixed first through early stopping on a validation set. The remaining hyperparameters are then searched with `RandomizedSearchCV`.

---

## MLOps Tooling

| Tool | Role in the project |
|---|---|
| **DVC** | Versioning of the `data/raw/` folder |
| **DagsHub** | Remote storage for the DVC data |
| **Prefect** | Orchestration of the training flow, automatic retries on failure |
| **MLflow** | Tracking of parameters and metrics, model registry |
| **FastAPI** | Serving the model through a REST API |
| **Streamlit** | Interface for testing the API |
| **Docker** | Packaging of the API and the model into a portable image |
| **GitHub Actions** | Continuous integration: linting and tests on every push |

The model logged in MLflow bundles the cleaning pipeline, the preprocessor and the model (`RentPricePipeline`). The API therefore receives raw input and applies exactly the same transformations as during training.

---

## Known Limitations

- **Underprediction of high rents.** All models underpredict rents above roughly 25,000–30,000 MAD. Errors grow with price. This is explained by data sparsity: fewer than 5% of training listings exceed 30,000 MAD. Sample weighting reduced the error on these properties by about 12%, without improving overall metrics. The unweighted model was kept.
- **Avito coverage.** The Avito scraping script does not cover Casablanca.
- **Local MLflow storage.** Runs and models are stored in `mlruns/` and `mlflow.db`, with no remote server. The data is backed up on DagsHub, but the trained models are not.

---

## Author

Lina Rahouti — AI engineering student at ENSIAS.