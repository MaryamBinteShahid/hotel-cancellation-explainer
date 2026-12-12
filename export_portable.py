"""
One-off script: re-save the model and explainer in a portable form.

Why: unpickling an XGBoost model can fail on some machines ("input stream corrupted").
XGBoost's own .ubj / .json model files are designed to be portable, so the app loads those instead.
Run this on a machine where artifacts/model.joblib and artifacts/explainer.joblib load fine.
"""
import joblib

model = joblib.load("artifacts/model.joblib")
art = joblib.load("artifacts/explainer.joblib")

joblib.dump(model.named_steps["pre"], "artifacts/preprocessor.joblib")             # fitted sklearn preprocessing
booster = model.named_steps["clf"].get_booster()
booster.save_model("artifacts/xgb_model.ubj")                                      # portable XGBoost model
booster.save_model("artifacts/xgb_model.json")                                     # second portable copy (fallback)
# the SHAP explainer is rebuilt from the model at startup, so it is not stored; everything else is kept
joblib.dump({k: v for k, v in art.items() if k != "shap_explainer"}, "artifacts/explainer_data.joblib")
print("Saved portable artifacts")
