"""Quick check that the artifacts load on this computer. Run:  python test_load.py"""
import xgboost, sklearn, shap, pandas
print("xgboost", xgboost.__version__, "| scikit-learn", sklearn.__version__, "| shap", shap.__version__, "| pandas", pandas.__version__)
from artifact_loader import load_artifacts
model, art = load_artifacts("artifacts")
x = art["shap_background_raw"][art["features"]].head(3)
print("Loaded OK. Example probabilities:", model.predict_proba(x)[:, 1].round(4))
