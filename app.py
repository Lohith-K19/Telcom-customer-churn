
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Telecom Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Telecom Customer Churn Analysis")
st.caption("Customer Retention | Exploratory Data Analysis | Risk Segmentation")

# Upload dataset
st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Telco Customer Churn CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your Telco Customer Churn CSV file to view the dashboard.")

    st.markdown("""
    ### How to proceed
    1. Download the Telco Customer Churn dataset from Kaggle.
    2. Click **Browse files** in the sidebar.
    3. Select the CSV file.
    4. The dashboard will automatically display the analysis.
    """)
    st.stop()

# Read dataset
try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Unable to read the file: {e}")
    st.stop()

# Clean column names and data
df.columns = df.columns.str.strip()

required_columns = [
    "customerID", "tenure", "MonthlyCharges",
    "Contract", "Churn"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error(f"Required columns missing: {missing}")
    st.stop()

df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

df["Churn"] = df["Churn"].astype(str).str.strip()
df = df.dropna(subset=["tenure", "MonthlyCharges", "Churn"])

# Sidebar filters
st.sidebar.header("Dashboard Filters")

contracts = sorted(df["Contract"].dropna().unique())

selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    contracts,
    default=contracts
)

churn_options = sorted(df["Churn"].dropna().unique())

selected_churn = st.sidebar.multiselect(
    "Customer Status",
    churn_options,
    default=churn_options
)

filtered = df[
    df["Contract"].isin(selected_contracts)
    & df["Churn"].isin(selected_churn)
].copy()

if filtered.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

# Calculate churn percentage
total_customers = len(filtered)
churned = (filtered["Churn"] == "Yes").sum()
retained = (filtered["Churn"] == "No").sum()
churn_rate = churned / total_customers * 100

# KPI cards
st.subheader("1. Customer Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", f"{total_customers:,}")
c2.metric("Churned Customers", f"{churned:,}")
c3.metric("Retained Customers", f"{retained:,}")
c4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.divider()

# Churn distribution
st.subheader("2. Churn Distribution")

col1, col2 = st.columns(2)

with col1:
    churn_data = filtered["Churn"].value_counts().reset_index()
    churn_data.columns = ["Customer Status", "Customers"]

    fig = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        title="Churned vs Retained Customers",
        hole=0.4
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    contract_data = (
        filtered.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        contract_data,
        x="Contract",
        y="Churn Rate",
        color="Contract",
        text_auto=".1f",
        title="Churn Rate by Contract Type"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# Tenure analysis
st.subheader("3. Customer Tenure Analysis")

df_tenure = filtered.copy()

df_tenure["Tenure Group"] = pd.cut(
    df_tenure["tenure"],
    bins=[-1, 11, 23, 47, float("inf")],
    labels=["0-11 Months", "12-23 Months", "24-47 Months", "48+ Months"]
)

tenure_data = (
    df_tenure.groupby("Tenure Group", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="Churn Rate")
)

fig = px.bar(
    tenure_data,
    x="Tenure Group",
    y="Churn Rate",
    color="Churn Rate",
    text_auto=".1f",
    title="Churn Rate by Customer Tenure"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# Monthly charges analysis
st.subheader("4. Monthly Charges Analysis")

df_charges = filtered.copy()

df_charges["Charge Group"] = pd.cut(
    df_charges["MonthlyCharges"],
    bins=[0, 35, 70, 90, float("inf")],
    labels=["Below $35", "$35-$70", "$70-$90", "$90+"]
)

charge_data = (
    df_charges.groupby("Charge Group", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="Churn Rate")
)

fig = px.bar(
    charge_data,
    x="Charge Group",
    y="Churn Rate",
    color="Charge Group",
    text_auto=".1f",
    title="Churn Rate by Monthly Charges"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# Support and security analysis
st.subheader("5. Customer Support and Security Analysis")

if "TechSupport" in filtered.columns and "OnlineSecurity" in filtered.columns:

    support_data = (
        filtered.groupby(["TechSupport", "OnlineSecurity"])["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        support_data,
        x="TechSupport",
        y="Churn Rate",
        color="OnlineSecurity",
        barmode="group",
        text_auto=".1f",
        title="Churn by Technical Support and Online Security"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Tech support and online security are service-related indicators, "
        "not direct customer complaint records."
    )
else:
    st.info("Support or security columns are not available in this dataset.")

st.divider()

# Risk segmentation
st.subheader("6. Customer Risk Segmentation")

risk_df = filtered.copy()

# Simple rule-based risk score
risk_df["RiskScore"] = 0

risk_df.loc[risk_df["tenure"] < 12, "RiskScore"] += 2

risk_df.loc[
    risk_df["Contract"] == "Month-to-month", "RiskScore"
] += 2

risk_df.loc[
    risk_df["MonthlyCharges"] >= 70, "RiskScore"
] += 1

if "TechSupport" in risk_df.columns:
    risk_df.loc[
        risk_df["TechSupport"] == "No", "RiskScore"
    ] += 1

if "OnlineSecurity" in risk_df.columns:
    risk_df.loc[
        risk_df["OnlineSecurity"] == "No", "RiskScore"
    ] += 1

risk_df["RiskSegment"] = pd.cut(
    risk_df["RiskScore"],
    bins=[-1, 1, 3, 10],
    labels=["Low", "Medium", "High"]
)

risk_summary = (
    risk_df.groupby("RiskSegment", observed=False)
    .agg(
        Customers=("customerID", "count"),
        Actual_Churn_Rate=(
            "Churn",
            lambda x: (x == "Yes").mean() * 100
        ),
        Average_Monthly_Charges=("MonthlyCharges", "mean")
    )
    .reset_index()
)

col1, col2 = st.columns(2)

with col1:
    fig = px.pie(
        risk_summary,
        names="RiskSegment",
        values="Customers",
        title="Customer Distribution by Risk Segment",
        hole=0.4
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.bar(
        risk_summary,
        x="RiskSegment",
        y="Actual_Churn_Rate",
        color="RiskSegment",
        text_auto=".1f",
        title="Actual Churn Rate by Risk Segment"
    )
    st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    risk_summary.round(2),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Risk segments are based on simple rules, not a trained machine learning model."
)

st.divider()

# Revenue analysis
st.subheader("7. Revenue Impact")

churned_customers = filtered[filtered["Churn"] == "Yes"]

monthly_revenue_lost = churned_customers["MonthlyCharges"].sum()

r1, r2 = st.columns(2)

r1.metric(
    "Monthly Charges of Churned Customers",
    f"${monthly_revenue_lost:,.2f}"
)

r2.metric(
    "Annualized Equivalent",
    f"${monthly_revenue_lost * 12:,.2f}"
)

st.caption(
    "Annualized equivalent is calculated as monthly charges multiplied by 12. "
    "It is not a forecast of future revenue."
)

st.divider()

# Customer data
st.subheader("8. Customer Details")

st.dataframe(filtered, use_container_width=True)

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Filtered Customer Data",
    data=csv,
    file_name="filtered_churn_customers.csv",
    mime="text/csv"
)

# Recommendations
st.subheader("9. Business Recommendations")

st.markdown("""
1. **Contract Retention:** Encourage month-to-month customers to choose longer contracts.
2. **Customer Onboarding:** Provide additional support during the first 12 months.
3. **Technical Support:** Improve technical support and online security services.
4. **Pricing Strategy:** Review pricing for customers with high monthly charges.
5. **Retention Campaigns:** Prioritize customers in the high-risk segment.
6. **Regular Monitoring:** Analyse churn patterns every month.
""")

st.success("Dashboard analysis completed successfully!")
