# Project 3 – Predictive Maintenance (engine condition)

Capstone project (AIML). A model that reads six engine sensors and predicts
whether the engine needs maintenance, with an automated GitHub Actions pipeline
and a Streamlit app.

**Live app:** https://project3-engine-predictive-maintenance.streamlit.app

## Repository layout

| Path | Contents |
|---|---|
| `data/` | `engine_data.csv` (19,535 engines) and `dataset_registry.json` (fingerprint of the registered file) |
| `src/register_data.py` | Validates the dataset against the expected columns and prints a summary |
| `src/prepare_data.py` | Cleans the data and writes the stratified train/test split |
| `src/train_model.py` | Tunes six tree-based models with MLflow tracking and saves the best one |
| `models/` | Best model, its metadata and the model comparison, committed by the pipeline |
| `app/app.py` | Streamlit app that loads the committed model; `app/requirements.txt` lists its dependencies |
| `tests/` | Headless smoke tests of the app |
| `.github/workflows/pipeline.yml` | The automated pipeline |
| `notebooks/` | Executed analysis notebook |
| `report/` | Report generator, figures and the report PDFs |

## Pipeline

A push to `main` that changes the data, the code, the app or the workflow runs
five jobs in sequence:

1. **register**: validate the dataset
2. **prepare**: clean and split; the splits are passed on as a workflow artifact
3. **train**: tune the models, log every trial to MLflow, pick the best model
4. **test-app**: run the Streamlit app headless against the new model
5. **commit-model**: push the new model to `main`

Streamlit Community Cloud redeploys the app from `main` after each push.

## Run locally

```
pip install -r requirements.txt
python src/register_data.py
python src/prepare_data.py
python src/train_model.py
pip install -r app/requirements.txt
streamlit run app/app.py
```
