# app.py - Zomato Data Analysis Dashboard + ML Prediction (FINAL)

import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Zomato Dashboard + ML Prediction",
    layout="wide"
)

st.title("🍽 Zomato Data Analysis Dashboard")

# ---------------- Sidebar Navigation ----------------
menu = st.sidebar.radio(
    "📌 Navigation",
    ["Dashboard", "ML Prediction", "Insights"]
)

# ---------------- File Paths ----------------
DATA_CSV = "Zomato data.csv"
MODEL_PATH = "model_joblib.pkl"

# ---------------- Load Data ----------------
@st.cache_data(ttl=600)
def load_data():
    if os.path.exists(DATA_CSV):
        return pd.read_csv(DATA_CSV, low_memory=False)
    return None

df = load_data()

if df is None:
    st.error("❌ Zomato data.csv not found in project folder")
    st.stop()

# ---------------- Detect Columns ----------------
rate_col = next((c for c in df.columns if "rate" in c.lower()), None)
cost_col = next((c for c in df.columns if "cost" in c.lower()), None)
votes_col = next((c for c in df.columns if "vote" in c.lower()), None)

# ---------------- Sidebar Filters ----------------
st.sidebar.markdown("### 🔍 Filters")

if "listed_in(type)" in df.columns:
    selected_type = st.sidebar.selectbox(
        "Select Restaurant Type",
        ["All"] + sorted(df["listed_in(type)"].dropna().unique())
    )

    if selected_type != "All":
        df = df[df["listed_in(type)"] == selected_type]

if "cuisines" in df.columns:
    selected_cuisine = st.sidebar.selectbox(
        "Select Cuisine",
        ["All"] + sorted(
            df["cuisines"]
            .dropna()
            .str.split(",")
            .str[0]
            .unique()
        )
    )

    if selected_cuisine != "All":
        df = df[df["cuisines"].str.contains(selected_cuisine, na=False)]

# ---------------- KPI Card Function ----------------
def kpi_card(title, value, subtitle):
    return f"""
    <div style="
        background: linear-gradient(135deg,#e6fffa,#ffffff);
        padding:16px;
        border-radius:12px;
        width:230px;
        margin:8px;
        display:inline-block;
        box-shadow:0 4px 10px rgba(0,0,0,0.08);
    ">
        <div style="font-size:13px;color:#065f46">{title}</div>
        <div style="font-size:22px;font-weight:700;color:#0f766e">{value}</div>
        <div style="font-size:11px;color:#475569">{subtitle}</div>
    </div>
    """

# ================= DASHBOARD =================
if menu == "Dashboard":

    st.subheader("📊 Overview")

    total_rest = len(df)

    if rate_col:
        ratings = (
            df[rate_col]
            .astype(str)
            .str.extract(r"(\d+(\.\d+)?)")[0]
            .astype(float)
        )
        avg_rating = round(ratings.mean(), 2)
    else:
        avg_rating = "N/A"

    if cost_col:
        costs = (
            df[cost_col]
            .astype(str)
            .str.replace(",", "")
            .str.extract(r"(\d+)")[0]
            .astype(float)
        )
        avg_cost = int(costs.mean())
    else:
        avg_cost = "N/A"

    avg_votes = int(df[votes_col].mean()) if votes_col else "N/A"

    st.markdown(
        kpi_card("🍽 Restaurants", total_rest, "Dataset size") +
        kpi_card("⭐ Avg Rating", avg_rating, "Customer rating") +
        kpi_card("💰 Avg Cost", f"₹{avg_cost}", "Cost for two") +
        kpi_card("🗳 Avg Votes", avg_votes, "Engagement"),
        unsafe_allow_html=True
    )

    # ---------- Rating vs Cost ----------
    if rate_col and cost_col:
        st.subheader("📈 Rating vs Cost Analysis")

        temp = df.copy()
        temp["rating_num"] = ratings
        temp["cost_num"] = costs

        chart_df = temp[["rating_num", "cost_num"]].dropna()

        st.scatter_chart(chart_df, x="cost_num", y="rating_num")

        st.info(
            f"💡 Restaurants with average cost ₹{int(chart_df['cost_num'].mean())} "
            f"have approx rating {round(chart_df['rating_num'].mean(),2)} ⭐"
        )

    # ---------- Top Cuisines ----------
    if "cuisines" in df.columns:
        st.subheader("🍕 Top 10 Cuisines")
        top_cuisines = (
            df["cuisines"]
            .dropna()
            .str.split(",")
            .explode()
            .value_counts()
            .head(10)
        )
        st.bar_chart(top_cuisines)

    st.subheader("📄 Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ================= ML PREDICTION =================
elif menu == "ML Prediction":

    st.subheader("🤖 Predict Restaurant Rating")

    if not os.path.exists(MODEL_PATH):
        st.warning("ML model not found. Run ml_model.py first.")
    else:
        saved = joblib.load(MODEL_PATH)
        model = saved["model"]
        features = saved["features"]
        top_cuisines = saved.get("top_cuisines", [])

        col1, col2 = st.columns(2)

        with col1:
            cost_input = st.number_input("Cost for two (₹)", 0, 5000, 400, 50)
            votes_input = st.number_input("Votes", 0, 10000, 100, 1)
            online = st.selectbox("Online Order", ["Yes", "No"])
            book = st.selectbox("Table Booking", ["Yes", "No"])

        with col2:
            cuisine = st.selectbox(
                "Primary Cuisine",
                top_cuisines if top_cuisines else ["Other"]
            )

        if st.button("Predict Rating"):
            row = {f: 0 for f in features}

            for f in row:
                if "cost" in f:
                    row[f] = cost_input
                if "vote" in f:
                    row[f] = votes_input
                if f == "online_num":
                    row[f] = 1 if online == "Yes" else 0
                if f == "book_num":
                    row[f] = 1 if book == "Yes" else 0
                if f.startswith("cul_first_") and f.replace("cul_first_", "") == cuisine:
                    row[f] = 1

            X = pd.DataFrame([row], columns=features)

            pred = round(float(model.predict(X)[0]), 2)
            st.success(f"⭐ Predicted Rating: {pred}")

# ================= INSIGHTS =================
elif menu == "Insights":

    st.subheader("💡 Key Insights")

    if votes_col:
        top_rest = df.sort_values(votes_col, ascending=False).iloc[0]
        st.success(f"🏆 Most popular restaurant: {top_rest['name']}")

    st.write("✔ Restaurants with moderate pricing perform best")
    st.write("✔ Higher votes indicate higher trust")
    st.write("✔ Cuisine diversity improves success")

# ---------------- Footer ----------------
st.markdown("---")
st.caption("End-to-End Zomato Data Analytics & ML Dashboard using Streamlit")