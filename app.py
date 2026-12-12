"""
Hotel booking cancellation predictor with LIME and SHAP explanations.

The app only LOADS saved artifacts (artifacts/model.joblib and artifacts/explainer.joblib).
It never trains anything. All explanation logic lives in explain_utils.py, the same file
the notebook 03_explanations.ipynb uses, so the app and the notebook give identical numbers.
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import explain_utils as eu
from artifact_loader import load_artifacts as _load_artifacts

st.set_page_config(page_title="Hotel cancellation risk", page_icon="🏨", layout="wide")

ART_DIR = "artifacts"
SCHEMA_PATH = "data/processed/input_schema.json"

# Allowed ranges for numeric inputs (min, max, default). If input_schema.json from notebook 01
# is present, its training-set min/max replace these limits.
NUMERIC_DEFAULTS = {
    "lead_time": (0, 709, 49),
    "stays_in_weekend_nights": (0, 14, 1),
    "stays_in_week_nights": (0, 34, 2),
    "adults": (0, 50, 2),
    "children": (0, 10, 0),
    "babies": (0, 10, 0),
    "previous_cancellations": (0, 26, 0),
    "previous_bookings_not_canceled": (0, 72, 0),
    "booking_changes": (0, 21, 0),
    "days_in_waiting_list": (0, 391, 0),
    "required_car_parking_spaces": (0, 8, 0),
    "total_of_special_requests": (0, 5, 0),
}
ADR_RANGE = (0.0, 1000.0, 100.0)
MONTH_DAYS = {"January": 31, "February": 29, "March": 31, "April": 30, "May": 31, "June": 30, "July": 31,
              "August": 31, "September": 30, "October": 31, "November": 30, "December": 31}
MONTHS = list(MONTH_DAYS)


@st.cache_resource(show_spinner="Loading model and explainers...")
def load_artifacts():
    return _load_artifacts(ART_DIR)


@st.cache_data
def load_limits():
    limits = dict(NUMERIC_DEFAULTS)
    if os.path.exists(SCHEMA_PATH):
        ranges = json.load(open(SCHEMA_PATH))["numeric_ranges"]
        for k, (lo, hi, default) in NUMERIC_DEFAULTS.items():
            if k in ranges:
                limits[k] = (int(ranges[k]["min"]), int(ranges[k]["max"]), int(ranges[k]["median"]))
    return limits


model, art = load_artifacts()
limits = load_limits()
choices = art["cat_maps"]

PRETTY = eu.PRETTY

st.title("🏨 Hotel booking cancellation risk")
st.write("Enter the details of one booking. The app predicts the chance it will be cancelled and explains "
         "**why**, using two methods: **SHAP** and **LIME**.")

# --------------------------------------------------------------------------- #
# Input form
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Explanation settings")
    seed = st.number_input("LIME random seed", min_value=0, max_value=10_000, value=42, step=1)
    n_samples = st.select_slider("LIME samples", options=[1000, 2000, 3000, 5000], value=5000,
                                 help="More samples is slower but more stable.")
    st.caption("Both methods explain the same output: the model's probability of cancellation (0 to 1).")


def num(name, label, step=1):
    lo, hi, default = limits[name]
    return st.number_input(label, min_value=lo, max_value=hi, value=min(max(default, lo), hi), step=step,
                           help=f"Allowed range: {lo} to {hi}")


with st.form("booking"):
    st.subheader("Booking details")
    c1, c2, c3 = st.columns(3)
    with c1:
        hotel = st.selectbox("Hotel", choices["hotel"])
        arrival_month = st.selectbox("Arrival month", MONTHS, index=MONTHS.index("July"))
        arrival_day = st.number_input("Arrival day of month", min_value=1, max_value=31, value=16, step=1)
        lead_time = num("lead_time", "Lead time (days between booking and arrival)")
        weekend_nights = num("stays_in_weekend_nights", "Weekend nights")
        week_nights = num("stays_in_week_nights", "Week nights")
        meal = st.selectbox("Meal plan", choices["meal"], index=choices["meal"].index("BB"),
                            help="BB = bed and breakfast, HB = half board, FB = full board, SC = no meal package")
    with c2:
        adults = num("adults", "Adults")
        children = num("children", "Children")
        babies = num("babies", "Babies")
        country = st.selectbox("Guest country (3-letter code)", choices["country"],
                               index=choices["country"].index("PRT"))
        customer_type = st.selectbox("Customer type", choices["customer_type"],
                                     index=choices["customer_type"].index("Transient"))
        is_repeated_guest = st.selectbox("Returning guest?", [0, 1], format_func=lambda v: "Yes" if v else "No")
        reserved_room_type = st.selectbox("Reserved room type", choices["reserved_room_type"])
    with c3:
        market_segment = st.selectbox("Market segment", choices["market_segment"],
                                      index=choices["market_segment"].index("Online TA"))
        distribution_channel = st.selectbox("Distribution channel", choices["distribution_channel"],
                                            index=choices["distribution_channel"].index("TA/TO"))
        deposit_type = st.selectbox("Deposit type", choices["deposit_type"])
        has_agent = st.selectbox("Booked through a travel agent?", [0, 1], index=1,
                                 format_func=lambda v: "Yes" if v else "No")
        has_company = st.selectbox("Booked through a company?", [0, 1], format_func=lambda v: "Yes" if v else "No")
        adr = st.number_input("Average price per night (EUR)", min_value=ADR_RANGE[0], max_value=ADR_RANGE[1],
                              value=ADR_RANGE[2], step=5.0, help="Allowed range: 0 to 1000")
        previous_cancellations = num("previous_cancellations", "Previous cancellations by this guest")
        previous_ok = num("previous_bookings_not_canceled", "Previous completed bookings by this guest")

    with st.expander("More fields (booking history and requests)"):
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            booking_changes = num("booking_changes", "Changes made to the booking")
        with d2:
            waiting = num("days_in_waiting_list", "Days on waiting list")
        with d3:
            parking = num("required_car_parking_spaces", "Parking spaces requested")
        with d4:
            requests = num("total_of_special_requests", "Special requests")

    submitted = st.form_submit_button("Predict and explain", type="primary")

# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
if not submitted:
    st.info("Fill in the form and press **Predict and explain**.")
    st.stop()

errors = []
if adults + children + babies < 1:
    errors.append("A booking needs at least one guest (adults, children or babies).")
if arrival_day > MONTH_DAYS[arrival_month]:
    errors.append(f"{arrival_month} has at most {MONTH_DAYS[arrival_month]} days.")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

row = pd.DataFrame([{
    "lead_time": lead_time, "arrival_date_day_of_month": arrival_day,
    "stays_in_weekend_nights": weekend_nights, "stays_in_week_nights": week_nights,
    "adults": adults, "children": children, "babies": babies,
    "previous_cancellations": previous_cancellations, "previous_bookings_not_canceled": previous_ok,
    "booking_changes": booking_changes, "days_in_waiting_list": waiting, "adr": float(adr),
    "required_car_parking_spaces": parking, "total_of_special_requests": requests,
    "is_repeated_guest": is_repeated_guest, "has_agent": has_agent, "has_company": has_company,
    "hotel": hotel, "arrival_date_month": arrival_month, "meal": meal, "country": country,
    "market_segment": market_segment, "distribution_channel": distribution_channel,
    "reserved_room_type": reserved_room_type, "deposit_type": deposit_type, "customer_type": customer_type,
}])[art["features"]]
for col, dt in art["dtypes"].items():           # keep the same numeric types the model was trained on
    if dt.startswith(("int", "float")):
        row[col] = row[col].astype(dt)
row_s = row.iloc[0]

with st.spinner("Computing explanations..."):
    ex = eu.explain(model, art, row, seed=int(seed), num_samples=int(n_samples))

# --------------------------------------------------------------------------- #
# 1. Prediction
# --------------------------------------------------------------------------- #
st.header("1. Prediction")
predicted = "Cancelled" if ex.model_prob >= 0.5 else "Not cancelled"
m1, m2, m3 = st.columns(3)
m1.metric("Predicted outcome", predicted)
m2.metric("P(cancelled)", f"{ex.model_prob:.1%}")
m3.metric("P(not cancelled)", f"{1 - ex.model_prob:.1%}")
st.progress(float(ex.model_prob))
st.caption("The predicted class uses a 0.5 cut-off on the probability of cancellation.")

# --------------------------------------------------------------------------- #
# 2. Plain-language interpretation
# --------------------------------------------------------------------------- #
st.header("2. In plain words")
st.markdown(eu.plain_language(ex, row_s))
st.markdown(eu.LIMITATIONS)

# --------------------------------------------------------------------------- #
# 3. Local explanations
# --------------------------------------------------------------------------- #
st.header("3. Local explanations: SHAP and LIME")
st.info(f"**Scale:** both methods explain the **{art['output_scale']}**, "
        "and both are reported per original input feature (26 features, not one-hot columns).")
fig = eu.plot_side_by_side(ex, row_s)
st.pyplot(fig)
plt.close(fig)

with st.expander("SHAP waterfall (how the prediction builds up from the baseline)", expanded=True):
    fig = eu.shap_waterfall(ex, row_s)
    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------------------------------- #
# 4. Diagnostics
# --------------------------------------------------------------------------- #
st.header("4. Diagnostics")
d1, d2 = st.columns(2)
with d1:
    st.subheader("LIME diagnostics")
    st.table(pd.DataFrame({"Value": {
        "Black-box model prediction": f"{ex.model_out:.4f}",
        "Local surrogate prediction": f"{ex.lime_surrogate_pred:.4f}",
        "Local weighted fidelity (R²)": f"{ex.lime_fidelity_r2:.3f}",
    }}))
    st.caption("R² near 1 means the simple local model copies the black box well around this booking. "
               "A low value means LIME's weights should not be over-read.")
with d2:
    st.subheader("SHAP diagnostics")
    st.table(pd.DataFrame({"Value": {
        "Baseline (expected value)": f"{ex.shap_base:.4f}",
        "Reconstructed output (baseline + sum of SHAP values)": f"{ex.shap_reconstructed:.4f}",
        "Absolute reconstruction error": f"{ex.shap_abs_error:.2e}",
        "Output scale": "probability (0 to 1)",
    }}))
    st.caption("The error should be essentially zero, because SHAP values for tree models add up exactly.")

# --------------------------------------------------------------------------- #
# 5. Agreement
# --------------------------------------------------------------------------- #
st.header("5. Agreement between LIME and SHAP")
a1, a2, a3 = st.columns(3)
a1.metric("Top-3 feature agreement", f"{ex.top3_agreement:.2f}", help="Shared features in both top-3 lists, divided by 3")
if pd.notna(ex.directional_agreement):
    a2.metric("Directional agreement", f"{ex.directional_agreement:.0%}",
              help="Share of the common top-3 features where both methods push the same way")
else:
    a2.metric("Directional agreement", "n/a", help="No feature is in both top-3 lists")
a3.metric("Shared top-3 features", len(ex.shared))
t1, t2 = st.columns(2)
t1.markdown("**SHAP top 3:** " + ", ".join(PRETTY.get(f, f) for f in ex.top3_shap))
t2.markdown("**LIME top 3:** " + ", ".join(PRETTY.get(f, f) for f in ex.top3_lime))

with st.expander("All feature values (SHAP and LIME)"):
    st.dataframe(pd.DataFrame({"value": row_s.astype(str), "SHAP": ex.shap_values, "LIME": ex.lime_weights})
                 .sort_values("SHAP", key=lambda s: s.abs(), ascending=False))
