"""
Shared explanation code for the notebook (03_explanations.ipynb) and the Streamlit app.

Both LIME and SHAP explain the SAME model output: the predicted PROBABILITY that the
booking is cancelled, P(is_canceled = 1), from the saved XGBoost pipeline.
Both report results per ORIGINAL input feature (26 features), not per one-hot column.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

SCALES = {"probability": "probability of cancellation (0 to 1)",
          "log-odds": "log-odds of cancellation (log of p / (1 - p)); 0 = 50% chance"}


# --------------------------------------------------------------------------- #
# Building and saving the explainer artifacts (done once, offline)
# --------------------------------------------------------------------------- #
def build_explainer_artifacts(model, X_train: pd.DataFrame, cfg: dict,
                              n_background: int = 100, n_lime_train: int = 5000, seed: int = 42,
                              output: str = "probability", kernel_width: float | None = None,
                              discretize: bool = True) -> dict:
    """Everything the app needs to explain a prediction, without touching the training data again."""
    features, cats = cfg["features"], cfg["categorical"] + cfg["binary"]
    rng = np.random.RandomState(seed)

    # SHAP: background sample, transformed by the fitted preprocessor
    bg_raw = X_train.sample(n_background, random_state=rng)
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    bg = pre.transform(bg_raw)
    shap_explainer = shap.TreeExplainer(clf, data=bg, feature_perturbation="interventional",
                                        model_output="probability" if output == "probability" else "raw")

    # map every encoded column back to the original feature it came from
    enc_names = list(pre.get_feature_names_out())
    enc_to_orig = []
    for name in enc_names:
        if name in features:
            enc_to_orig.append(name)
        else:  # one-hot column such as "deposit_type_Non Refund" or "country_infrequent_sklearn"
            enc_to_orig.append(next(f for f in sorted(features, key=len, reverse=True) if name.startswith(f + "_")))

    # LIME: categorical columns are integer codes; keep the code <-> label tables
    lime_train_raw = X_train.sample(min(n_lime_train, len(X_train)), random_state=rng)
    cat_maps = {c: sorted(X_train[c].astype(str).unique().tolist()) for c in cats}
    lime_train = encode_for_lime(lime_train_raw, features, cat_maps)

    return {"features": features, "categorical": cats, "cat_maps": cat_maps,
            "enc_names": enc_names, "enc_to_orig": enc_to_orig,
            "shap_explainer": shap_explainer, "shap_background_raw": bg_raw,
            "lime_train": lime_train, "output": output, "output_scale": SCALES[output],
            "kernel_width": kernel_width, "discretize": discretize,
            "dtypes": {c: str(X_train[c].dtype) for c in features}}


def encode_for_lime(df: pd.DataFrame, features: list, cat_maps: dict) -> np.ndarray:
    out = df[features].copy()
    for c, values in cat_maps.items():
        lookup = {v: i for i, v in enumerate(values)}
        # a category never seen in training (e.g. a rare country) gets the last code
        out[c] = out[c].astype(str).map(lambda v: lookup.get(v, len(values) - 1))
    return out.astype(float).to_numpy()


def decode_from_lime(arr: np.ndarray, features: list, cat_maps: dict, dtypes: dict) -> pd.DataFrame:
    df = pd.DataFrame(arr, columns=features)
    for c, values in cat_maps.items():
        codes = np.clip(np.rint(df[c]).astype(int), 0, len(values) - 1)
        df[c] = [values[i] for i in codes]
        if dtypes.get(c, "object") != "object":
            df[c] = df[c].astype(dtypes[c])
    return df


# --------------------------------------------------------------------------- #
# Explaining one booking
# --------------------------------------------------------------------------- #
@dataclass
class Explanation:
    model_prob: float
    model_out: float                  # the explained output (= model_prob on the probability scale)
    # SHAP
    shap_values: pd.Series            # per original feature, sums (with base) to model_prob
    shap_base: float
    shap_reconstructed: float
    shap_abs_error: float
    # LIME
    lime_weights: pd.Series           # per original feature, local linear weight
    lime_labels: dict                 # feature -> readable condition, e.g. "lead_time > 160.00"
    lime_fidelity_r2: float
    lime_surrogate_pred: float
    lime_intercept: float
    # agreement
    top3_shap: list = field(default_factory=list)
    top3_lime: list = field(default_factory=list)
    top3_agreement: float = np.nan
    shared: list = field(default_factory=list)
    directional_agreement: float = np.nan


def predict_proba_df(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df)[:, 1]


def model_output(model, art: dict, df: pd.DataFrame) -> np.ndarray:
    """The quantity BOTH explainers explain: probability or log-odds of cancellation."""
    p = np.clip(predict_proba_df(model, df), 1e-7, 1 - 1e-7)
    return p if art["output"] == "probability" else np.log(p / (1 - p))


def explain_shap(model, art: dict, row: pd.DataFrame):
    x = model.named_steps["pre"].transform(row[art["features"]])
    sv = art["shap_explainer"].shap_values(x)
    sv = np.asarray(sv).reshape(-1)  # (n_encoded,)
    base = float(np.ravel(art["shap_explainer"].expected_value)[0])
    per_feature = pd.Series(sv, index=art["enc_to_orig"]).groupby(level=0).sum().reindex(art["features"])
    return per_feature, base


def make_lime_explainer(art: dict, seed: int) -> LimeTabularExplainer:
    feats, cats = art["features"], art["categorical"]
    return LimeTabularExplainer(
        training_data=art["lime_train"], mode="regression", feature_names=feats,
        categorical_features=[feats.index(c) for c in cats],
        categorical_names={feats.index(c): art["cat_maps"][c] for c in cats},
        discretize_continuous=art.get("discretize", True),
        kernel_width=art.get("kernel_width"), random_state=seed)


def explain_lime(model, art: dict, row: pd.DataFrame, dtypes: dict, seed: int = 42,
                 num_samples: int = 5000, explainer: LimeTabularExplainer | None = None):
    feats = art["features"]
    lime_exp = explainer or make_lime_explainer(art, seed)
    fn = lambda a: model_output(model, art, decode_from_lime(a, feats, art["cat_maps"], dtypes))
    x = encode_for_lime(row, feats, art["cat_maps"])[0]
    e = lime_exp.explain_instance(x, fn, num_features=len(feats), num_samples=num_samples)
    weights = pd.Series(dict(e.local_exp[1])).rename(index=lambda i: feats[i]).reindex(feats).fillna(0.0)
    labels = {feats[i]: lbl for (i, _), (lbl, _) in zip(e.local_exp[1], e.as_list(label=1))}
    return weights, labels, float(e.score), float(np.ravel(e.local_pred)[0]), float(e.intercept[1])


def agreement(shap_vals: pd.Series, lime_w: pd.Series, k: int = 3):
    top_s = shap_vals.abs().sort_values(ascending=False).index[:k].tolist()
    top_l = lime_w.abs().sort_values(ascending=False).index[:k].tolist()
    shared = [f for f in top_s if f in top_l]
    if shared:
        same = [np.sign(shap_vals[f]) == np.sign(lime_w[f]) for f in shared]
        direction = float(np.mean(same))
    else:
        direction = np.nan  # no shared features -> directional agreement not defined
    return top_s, top_l, len(shared) / k, shared, direction


def explain(model, art: dict, row: pd.DataFrame, dtypes: dict | None = None, seed: int = 42,
            num_samples: int = 5000, lime_explainer: LimeTabularExplainer | None = None) -> Explanation:
    dtypes = dtypes or art["dtypes"]
    row = row[art["features"]].iloc[[0]]
    p = float(predict_proba_df(model, row)[0])
    out = float(model_output(model, art, row)[0])
    sv, base = explain_shap(model, art, row)
    recon = base + float(sv.sum())
    w, labels, r2, local_pred, intercept = explain_lime(model, art, row, dtypes, seed, num_samples, lime_explainer)
    top_s, top_l, agr, shared, direc = agreement(sv, w)
    return Explanation(p, out, sv, base, recon, abs(recon - out), w, labels, r2, local_pred, intercept,
                       top_s, top_l, agr, shared, direc)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def plot_side_by_side(ex: Explanation, row: pd.Series, k: int = 10, title: str = ""):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * k + 1.6))
    for ax, vals, name in [(axes[0], ex.shap_values, "SHAP value"), (axes[1], ex.lime_weights, "LIME weight")]:
        top = vals.reindex(vals.abs().sort_values(ascending=False).index[:k])[::-1]
        if name == "SHAP value":
            labels = [f"{f} = {row[f]}" for f in top.index]
        else:
            labels = [ex.lime_labels.get(f, f) for f in top.index]
        ax.barh(labels, top.values, color=np.where(top.values > 0, "#DD8452", "#4C72B0"))
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel(f"{name}  (orange = raises cancellation probability)")
    axes[0].set_title(f"SHAP  |  base {ex.shap_base:.3f} -> output {ex.shap_reconstructed:.3f}")
    axes[1].set_title(f"LIME  |  fidelity R² {ex.lime_fidelity_r2:.2f}, surrogate {ex.lime_surrogate_pred:.3f}")
    fig.suptitle(title or f"Model P(cancel) = {ex.model_prob:.3f}   |   top-3 agreement {ex.top3_agreement:.2f}", y=1.0)
    fig.tight_layout()
    return fig


def shap_waterfall(ex: Explanation, row: pd.Series, max_display: int = 12):
    import matplotlib.pyplot as plt
    feats = list(ex.shap_values.index)
    e = shap.Explanation(values=ex.shap_values.values, base_values=ex.shap_base,
                         data=np.array([str(row[f]) for f in feats], dtype=object), feature_names=feats)
    plt.figure()
    shap.plots.waterfall(e, max_display=max_display, show=False)
    fig = plt.gcf(); fig.set_size_inches(8, 0.4 * max_display + 1.5); fig.tight_layout()
    return fig


def diagnostics_table(ex: Explanation, scale: str = SCALES["probability"]) -> pd.DataFrame:
    rows = [
        ("Black-box model prediction", ex.model_out),
        ("LIME: local surrogate prediction", ex.lime_surrogate_pred),
        ("LIME: local weighted fidelity (R²)", ex.lime_fidelity_r2),
        ("SHAP: baseline / expected value", ex.shap_base),
        ("SHAP: reconstructed output (baseline + sum of SHAP values)", ex.shap_reconstructed),
        ("SHAP: absolute reconstruction error", ex.shap_abs_error),
        ("Top-3 feature agreement", ex.top3_agreement),
        ("Directional agreement (shared top-3 features)", ex.directional_agreement),
    ]
    df = pd.DataFrame(rows, columns=["Quantity", "Value"]).set_index("Quantity")
    df.attrs["scale"] = scale
    return df


# --------------------------------------------------------------------------- #
# Plain-language text for non-technical users
# --------------------------------------------------------------------------- #
PRETTY = {
    "lead_time": "days between booking and arrival", "arrival_date_day_of_month": "day of the month of arrival",
    "stays_in_weekend_nights": "weekend nights", "stays_in_week_nights": "week nights", "adults": "number of adults",
    "children": "number of children", "babies": "number of babies",
    "previous_cancellations": "previous cancellations by this guest",
    "previous_bookings_not_canceled": "previous completed stays", "booking_changes": "changes made to the booking",
    "days_in_waiting_list": "days on the waiting list", "adr": "average price per night",
    "required_car_parking_spaces": "parking spaces requested", "total_of_special_requests": "special requests",
    "is_repeated_guest": "returning guest", "has_agent": "booked through a travel agent",
    "has_company": "booked through a company", "hotel": "hotel type", "arrival_date_month": "arrival month",
    "meal": "meal plan", "country": "guest's country", "market_segment": "market segment",
    "distribution_channel": "booking channel", "reserved_room_type": "room type", "deposit_type": "deposit type",
    "customer_type": "customer type",
}


def plain_language(ex: Explanation, row: pd.Series) -> str:
    def describe(f):
        return f"the {PRETTY.get(f, f)} ({row[f]})"
    up = [f for f in ex.shap_values.abs().sort_values(ascending=False).index[:5] if ex.shap_values[f] > 0][:3]
    down = [f for f in ex.shap_values.abs().sort_values(ascending=False).index[:5] if ex.shap_values[f] < 0][:3]
    risk = "high" if ex.model_prob >= 0.6 else "moderate" if ex.model_prob >= 0.35 else "low"
    txt = [f"The model gives this booking a **{ex.model_prob:.0%} chance of being cancelled**, which is **{risk}** "
           f"compared with a typical booking ({ex.shap_base:.0%})."]
    if up:
        txt.append("The main things **raising** the risk are " + ", ".join(describe(f) for f in up) + ".")
    if down:
        txt.append("The main things **lowering** the risk are " + ", ".join(describe(f) for f in down) + ".")
    if ex.top3_agreement >= 2 / 3:
        txt.append("Both explanation methods broadly agree on the most important factors, so this explanation is fairly reliable.")
    else:
        txt.append("The two explanation methods **disagree** on what matters most here, so treat this explanation with extra caution.")
    if ex.lime_fidelity_r2 < 0.5:
        txt.append("LIME's simple approximation fits the model poorly around this booking, so its ranking is less trustworthy.")
    return " ".join(txt)


LIMITATIONS = (
    "**Limitations.** These explanations describe how the *model* reasons, not what actually causes guests to cancel. "
    "They show associations learned from 2015–2017 data for two Portuguese hotels and may not hold elsewhere. "
    "LIME is an approximation built from random samples, so its results can change slightly between runs. "
    "SHAP splits credit between features that move together (e.g. booking channel and market segment), "
    "so the credit given to one of them can be somewhat arbitrary. Use the explanation to support a human decision, not replace it."
)
