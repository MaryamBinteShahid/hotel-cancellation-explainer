# Hotel booking cancellation: explainable ML app

Predicts whether a hotel booking will be cancelled (XGBoost) and explains each prediction with SHAP and LIME.
Dataset: Hotel Booking Demand (Antonio, Almeida and Nunes, 2019), Kaggle upload by jessemostipak.

**Live app:** https://hotel-cancellation-explainer-g3uegz4hnmjh5s7mwna2af.streamlit.app/

## Run the app locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The app only **loads** `artifacts/model.joblib` and `artifacts/explainer.joblib`. It never retrains.
Python 3.13 was used to build the artifacts. Use the pinned versions in `requirements.txt`,
because the saved files are pickles and need matching library versions.

## Reproduce the experiments
1. Put `hotel_bookings.csv` in `data/` (download from Kaggle, "Hotel booking demand").
2. Run the notebooks in order:
   - `01_eda_preprocessing.ipynb`: cleaning and the train / validation / test split (writes `data/processed/`)
   - `02_modelling.ipynb`: tuning, model comparison, final test scores (writes `artifacts/model.joblib`, `experiments/`)
   - `03_explanations.ipynb`: LIME and SHAP evaluation (writes `artifacts/explainer.joblib`, `experiments/`)

## Repository layout
| Path | Content |
|---|---|
| `app.py` | Streamlit web app |
| `explain_utils.py` | Shared LIME and SHAP code (used by the app and notebook 03) |
| `artifacts/` | Saved model and explainer |
| `experiments/` | CV results, scores, explanation evaluation CSVs, final model record |
| `figures/` | Charts used in the report |
| `data/processed/input_schema.json` | Optional. Training-set ranges used for input validation |

## What the app shows
Prediction and class probabilities, SHAP and LIME charts, LIME diagnostics (R², surrogate vs model prediction),
SHAP diagnostics (baseline, reconstructed output, absolute error, output scale), top-3 and directional agreement,
and a plain-language explanation with limitations.
