"""
Personal Finance Analyzer
--------------------------
A Streamlit web app that imports transaction data (CSV), automatically
categorizes expenses, visualizes spending trends, and predicts next
month's spending using a simple linear regression model.

Run with:
    streamlit run app.py
"""

import pandas as pd
import numpy as np 
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from datetime import datetime

st.set_page_config(page_title="Personal Finance Analyzer", layout="wide")

# ----------------------------------------------------------------------
# 1. Rule-based + ML categorization
# ----------------------------------------------------------------------

CATEGORY_KEYWORDS = {
    "Groceries": ["grocery", "supermarket", "walmart", "kroger", "bigbasket", "reliance fresh"],
    "Dining": ["restaurant", "cafe", "coffee", "starbucks", "mcdonald", "zomato", "swiggy"],
    "Transport": ["uber", "ola", "taxi", "fuel", "petrol", "metro", "gas station"],
    "Utilities": ["electricity", "water bill", "internet", "broadband", "phone bill"],
    "Entertainment": ["netflix", "spotify", "movie", "cinema", "prime video"],
    "Shopping": ["amazon", "flipkart", "mall", "clothing", "myntra"],
    "Rent": ["rent", "landlord", "housing"],
    "Health": ["pharmacy", "hospital", "doctor", "medical"],
    "Income": ["salary", "payroll", "deposit", "refund"],
}


def rule_based_category(description: str) -> str:
    """Assign a category based on keyword matching."""
    desc = description.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(k in desc for k in keywords):
            return category
    return "Other"


@st.cache_resource
def train_ml_categorizer(df: pd.DataFrame):
    """
    Train a lightweight text classifier (TF-IDF + Naive Bayes) on
    rule-labeled data, so the app can generalize to descriptions
    that don't match a keyword exactly.
    """
    labeled = df.copy()
    labeled["category"] = labeled["description"].apply(rule_based_category)
    known = labeled[labeled["category"] != "Other"]

    if known["category"].nunique() < 2:
        return None  # not enough variety to train

    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(known["description"], known["category"])
    return model


def categorize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["category"] = df["description"].apply(rule_based_category)

    ml_model = train_ml_categorizer(df)
    if ml_model is not None:
        unresolved = df["category"] == "Other"
        if unresolved.any():
            df.loc[unresolved, "category"] = ml_model.predict(df.loc[unresolved, "description"])
    return df


# ----------------------------------------------------------------------
# 2. Spending prediction (simple linear regression on monthly totals)
# ----------------------------------------------------------------------

def predict_next_month(monthly_totals: pd.Series) -> float:
    if len(monthly_totals) < 2:
        return float(monthly_totals.iloc[-1]) if len(monthly_totals) else 0.0

    X = np.arange(len(monthly_totals)).reshape(-1, 1)
    y = monthly_totals.values
    model = LinearRegression().fit(X, y)
    next_x = np.array([[len(monthly_totals)]])
    prediction = model.predict(next_x)[0]
    return max(prediction, 0.0)


# ----------------------------------------------------------------------
# 3. Sample data generator (used when no file is uploaded)
# ----------------------------------------------------------------------

def generate_sample_data() -> pd.DataFrame:
    np.random.seed(42)
    descriptions = [
        "Walmart Grocery", "Starbucks Coffee", "Uber Ride", "Netflix Subscription",
        "Amazon Purchase", "Electricity Bill", "Rent Payment", "Salary Deposit",
        "Pharmacy Purchase", "Zomato Order", "Metro Card Recharge", "Flipkart Order",
    ]
    amounts = {
        "Walmart Grocery": (-40, -120), "Starbucks Coffee": (-3, -8), "Uber Ride": (-10, -35),
        "Netflix Subscription": (-15, -15), "Amazon Purchase": (-20, -150),
        "Electricity Bill": (-60, -100), "Rent Payment": (-900, -900),
        "Salary Deposit": (2500, 2500), "Pharmacy Purchase": (-10, -60),
        "Zomato Order": (-8, -25), "Metro Card Recharge": (-15, -30),
        "Flipkart Order": (-15, -100),
    }

    rows = []
    start_date = pd.Timestamp("2025-01-01")
    for month_offset in range(9):
        month_start = start_date + pd.DateOffset(months=month_offset)
        num_transactions = np.random.randint(15, 25)
        for _ in range(num_transactions):
            desc = np.random.choice(descriptions)
            low, high = amounts[desc]
            amount = round(np.random.uniform(low, high), 2)
            day = np.random.randint(1, 28)
            rows.append({
                "date": month_start + pd.Timedelta(days=int(day)),
                "description": desc,
                "amount": amount,
            })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# ----------------------------------------------------------------------
# 4. Streamlit UI
# ----------------------------------------------------------------------

st.title("💰 Personal Finance Analyzer")
st.caption("Upload your bank transactions or explore with sample data.")

with st.sidebar:
    st.header("Data Input")
    uploaded_file = st.file_uploader(
        "Upload a CSV with columns: date, description, amount", type=["csv"]
    )
    use_sample = st.checkbox("Use sample data instead", value=uploaded_file is None)
    st.markdown("---")
    budget_limit = st.number_input("Monthly budget alert threshold ($)", min_value=0, value=1500)

if uploaded_file is not None and not use_sample:
    raw_df = pd.read_csv(uploaded_file, parse_dates=["date"])
else:
    raw_df = generate_sample_data()

raw_df["date"] = pd.to_datetime(raw_df["date"])
df = categorize_transactions(raw_df)
df["month"] = df["date"].dt.to_period("M").astype(str)

# Split income vs expenses
expenses = df[df["amount"] < 0].copy()
expenses["amount"] = expenses["amount"].abs()
income = df[df["amount"] > 0].copy()

# ----------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
total_spent = expenses["amount"].sum()
total_income = income["amount"].sum()
current_month = df["month"].max()
current_month_spend = expenses.loc[expenses["month"] == current_month, "amount"].sum()

monthly_totals = expenses.groupby("month")["amount"].sum().sort_index()
predicted_next = predict_next_month(monthly_totals)

col1.metric("Total Spent", f"${total_spent:,.2f}")
col2.metric("Total Income", f"${total_income:,.2f}")
col3.metric("This Month's Spend", f"${current_month_spend:,.2f}")
col4.metric("Predicted Next Month", f"${predicted_next:,.2f}")

if current_month_spend > budget_limit:
    st.warning(
        f"⚠️ You've exceeded your budget threshold of ${budget_limit:,.2f} this month!"
    )

st.markdown("---")

# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Spending by Category")
    cat_totals = expenses.groupby("category")["amount"].sum().sort_values(ascending=False)
    fig_pie = px.pie(
        names=cat_totals.index, values=cat_totals.values, hole=0.4,
        title="Category Breakdown"
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.subheader("Monthly Spending Trend")
    trend_df = monthly_totals.reset_index()
    trend_df.columns = ["month", "amount"]
    fig_line = px.line(trend_df, x="month", y="amount", markers=True, title="Spending Over Time")
    st.plotly_chart(fig_line, use_container_width=True)

st.subheader("Category Trend by Month")
pivot = expenses.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
fig_bar = px.bar(pivot, barmode="stack", title="Monthly Spending by Category")
st.plotly_chart(fig_bar, use_container_width=True)

# ----------------------------------------------------------------------
# Raw data table
# ----------------------------------------------------------------------
st.subheader("Transactions")
st.dataframe(
    df.sort_values("date", ascending=False)[["date", "description", "category", "amount"]],
    use_container_width=True,
)

st.caption(
    "Categorization uses keyword rules plus a Naive Bayes text classifier for "
    "unmatched descriptions. Prediction uses linear regression on monthly totals."
)