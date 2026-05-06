import streamlit as st
import pandas as pd
import joblib

st.set_page_config(layout="wide")

st.title("Firm Survival Prediction Dashboard")

# ==============================
# LOAD DATA + MODEL
# ==============================
df = pd.read_csv("final_dataset.csv")
rf_model = joblib.load("rf_model.pkl")

# ==============================
# REQUIRED FEATURES (MATCH TRAINING)
# ==============================
features = [
    "sector",
    "postcode_area",
    "company_type",
    "year",
    "survival_5y",
    "industry_risk",
    "age_years",
    "is_uk",
    "missing_postcode",
    "sector_risk_interaction"
]

# ==============================
# SIDEBAR FILTERS
# ==============================
st.sidebar.header("Filters")

year = st.sidebar.slider(
    "Incorporation Year",
    int(df['year'].min()),
    int(df['year'].max()),
    int(df['year'].median())
)

sector = st.sidebar.selectbox(
    "Sector (SIC)",
    sorted(df['sector'].dropna().unique())
)

region = st.sidebar.selectbox(
    "Postcode Area",
    sorted(df['postcode_area'].dropna().unique())
)

company_type = st.sidebar.selectbox(
    "Company Type",
    sorted(df['company_type'].dropna().unique())
)

# ==============================
# FILTER DATA
# ==============================
filtered = df[
    (df['year'] == year) &
    (df['sector'] == sector) &
    (df['postcode_area'] == region) &
    (df['company_type'] == company_type)
]

# ==============================
# PREDICTION
# ==============================
st.subheader("Predicted 5-Year Survival Probability")

if len(filtered) > 0:

    # IMPORTANT: use ONLY training features
    X_input = filtered[features]

    probs = rf_model.predict_proba(X_input)[:, 1]
    avg_prob = probs.mean()

    st.metric("Predicted Survival Probability", f"{avg_prob:.3f}")

    # Risk label
    if avg_prob < 0.5:
        st.error("High Risk of Failure")
    else:
        st.success("Likely to Survive")

else:
    st.warning("No data available for selected filters")

# ==============================
# ONS BENCHMARK
# ==============================
st.subheader("ONS Benchmark (Sector-Level)")

ons_val = df[df['sector'] == sector]['survival_5y'].mean()

if pd.notna(ons_val):
    ons_rate = ons_val / 100
    st.write(f"ONS 5-Year Survival Rate: {ons_rate:.3f}")

    if len(filtered) > 0:
        gap = avg_prob - ons_rate
        st.write(f"Model vs ONS Gap: {gap:.3f}")

# ==============================
# COHORT ANALYSIS
# ==============================
st.subheader("Cohort Survival Trend")

cohort = df.groupby('year')['survival_5yr'].mean()
st.line_chart(cohort)

# ==============================
# SECTOR ANALYSIS
# ==============================
st.subheader("Sector Survival")

sector_plot = df.groupby('sector')['survival_5yr'].mean()
st.bar_chart(sector_plot)

# ==============================
# REGION ANALYSIS
# ==============================
st.subheader("Regional Survival")

region_plot = df.groupby('postcode_area')['survival_5yr'].mean()
st.bar_chart(region_plot)