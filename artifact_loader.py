"""Loads the saved model and explainer for the app. Prefers the portable files (no XGBoost unpickling)."""
import os

import joblib
import shap
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def load_portable(art_dir: str = "artifacts"):
    pre = joblib.load(os.path.join(art_dir, "preprocessor.joblib"))
    clf = XGBClassifier()
    last_error = None
    for name in ("xgb_model.ubj", "xgb_model.json"):        # try the compact file first, then the JSON copy
        try:
            clf.load_model(os.path.join(art_dir, name))
            break
        except Exception as e:                                # noqa: BLE001
            last_error = e
    else:
        raise last_error
    model = Pipeline([("pre", pre), ("clf", clf)])
    art = joblib.load(os.path.join(art_dir, "explainer_data.joblib"))
    background = pre.transform(art["shap_background_raw"])   # same background the original explainer used
    art["shap_explainer"] = shap.TreeExplainer(
        clf, data=background, feature_perturbation="interventional",
        model_output="probability" if art["output"] == "probability" else "raw")
    return model, art


def load_artifacts(art_dir: str = "artifacts"):
    if os.path.exists(os.path.join(art_dir, "xgb_model.ubj")):
        return load_portable(art_dir)
    return (joblib.load(os.path.join(art_dir, "model.joblib")),
            joblib.load(os.path.join(art_dir, "explainer.joblib")))
