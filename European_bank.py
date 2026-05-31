import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="European Banking Churn Dashboard",
    page_icon="🏦",
    layout="wide"
)

# -------------------------
# LOAD DATA
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("European_Bank.csv")
    return df

df = load_data()

# -------------------------
# DATA CLEANING
# -------------------------
df = df.drop(columns=["Surname"], errors="ignore")

# Age Segments
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,30,45,60,100],
    labels=["<30","30-45","46-60","60+"]
)

# Credit Score Segments
df["Credit_Band"] = pd.cut(
    df["CreditScore"],
    bins=[0,500,700,1000],
    labels=["Low","Medium","High"]
)

# Tenure Groups
df["Tenure_Group"] = pd.cut(
    df["Tenure"],
    bins=[-1,2,5,10],
    labels=["New","Mid-Term","Long-Term"]
)

# Balance Segments
df["Balance_Group"] = pd.cut(
    df["Balance"],
    bins=[-1,1,100000,300000],
    labels=["Zero Balance","Low Balance","High Balance"]
)

st.sidebar.title("Filters")


# --- SIDEBAR FILTERS ---
st.sidebar.header("🔎 Filter Customers")

geo = st.sidebar.multiselect(
    "Geography",
    options=df["Geography"].unique(),
    default=list(df["Geography"].unique()),
    help="Select countries to include."
)
gender = st.sidebar.multiselect(
    "Gender",
    options=df["Gender"].unique(),
    default=list(df["Gender"].unique()),
    help="Select genders to include."
)
age_group = st.sidebar.multiselect(
    "Age Group",
    options=df["Age_Group"].cat.categories,
    default=list(df["Age_Group"].cat.categories),
    help="Select age groups."
)
credit_band = st.sidebar.multiselect(
    "Credit Band",
    options=df["Credit_Band"].cat.categories,
    default=list(df["Credit_Band"].cat.categories),
    help="Select credit score bands."
)
tenure_group = st.sidebar.multiselect(
    "Tenure Group",
    options=df["Tenure_Group"].cat.categories,
    default=list(df["Tenure_Group"].cat.categories),
    help="Select tenure groups."
)
balance_group = st.sidebar.multiselect(
    "Balance Group",
    options=df["Balance_Group"].cat.categories,
    default=list(df["Balance_Group"].cat.categories),
    help="Select balance groups."
)

filtered = df[
    (df["Geography"].isin(geo)) &
    (df["Gender"].isin(gender)) &
    (df["Age_Group"].isin(age_group)) &
    (df["Credit_Band"].isin(credit_band)) &
    (df["Tenure_Group"].isin(tenure_group)) &
    (df["Balance_Group"].isin(balance_group))
]

# -------------------------
# TITLE
# -------------------------
st.title("🏦 European Banking Churn Dashboard")

st.markdown("---")

# -------------------------
# KPIs
# -------------------------
total_customers = len(filtered)

churned = filtered["Exited"].sum()

churn_rate = round((churned / total_customers) * 100, 2)

avg_balance = round(filtered["Balance"].mean(), 2)

avg_salary = round(filtered["EstimatedSalary"].mean(), 2)

c1,c2,c3,c4 = st.columns(4)

c1.metric("Total Customers", total_customers)
c2.metric("Churned Customers", churned)
c3.metric("Churn Rate (%)", churn_rate)
c4.metric("Avg Balance", f"${avg_balance:,.0f}")

st.markdown("---")

# -------------------------
# GEOGRAPHY CHURN
# -------------------------
st.subheader("Geography-wise Churn")

geo_churn = (
    filtered.groupby("Geography")["Exited"]
    .mean()
    .reset_index()
)

geo_churn["Exited"] *= 100

fig1 = px.bar(
    geo_churn,
    x="Geography",
    y="Exited",
    color="Geography",
    title="Churn Rate by Country"
)

st.plotly_chart(fig1, width='stretch')
st.caption("Churn rate by country. Hover for details.")

# -------------------------
# AGE CHURN
# -------------------------
st.subheader("Age Group Churn")

age_churn = (
    filtered.groupby("Age_Group")["Exited"]
    .mean()
    .reset_index()
)

age_churn["Exited"] *= 100

fig2 = px.bar(
    age_churn,
    x="Age_Group",
    y="Exited",
    color="Age_Group"
)

st.plotly_chart(fig2, width='stretch')
st.caption("Churn rate by age group.")

# -------------------------
# TENURE ANALYSIS
# -------------------------
st.subheader("Tenure Churn Analysis")

tenure_churn = (
    filtered.groupby("Tenure_Group")["Exited"]
    .mean()
    .reset_index()
)

tenure_churn["Exited"] *= 100

fig3 = px.bar(
    tenure_churn,
    x="Tenure_Group",
    y="Exited",
    color="Tenure_Group"
)

st.plotly_chart(fig3, width='stretch')
st.caption("Churn rate by tenure group.")

# -------------------------
# CREDIT SCORE ANALYSIS
# -------------------------
st.subheader("Credit Score Churn")

credit_churn = (
    filtered.groupby("Credit_Band")["Exited"]
    .mean()
    .reset_index()
)

credit_churn["Exited"] *= 100

fig4 = px.pie(
    credit_churn,
    names="Credit_Band",
    values="Exited"
)

st.plotly_chart(fig4, width='stretch')
st.caption("Churn rate by credit score band.")

# -------------------------
# HIGH VALUE CHURNERS
# -------------------------
st.subheader("High Value Customer Churn")

high_value = filtered[
    filtered["Balance"] > filtered["Balance"].quantile(0.75)
]

hv_rate = round(
    high_value["Exited"].mean()*100,
    2
)

st.metric(
    "High Value Churn Rate (%)",
    hv_rate
)

fig5 = px.scatter(
    high_value,
    x="EstimatedSalary",
    y="Balance",
    color="Exited",
    hover_data=["CustomerId"]
)

st.plotly_chart(fig5, width='stretch')
st.caption("High value customer churn: Salary vs Balance.")

st.dataframe(filtered)

# --- DATA SCIENTIST TOOLS ---
st.markdown("---")
st.subheader("🔬 Data Scientist Tools")

with st.expander("Show summary statistics"):
    st.write(filtered.describe(include='all'))

with st.expander("Show correlation heatmap"):
    import seaborn as sns
    import matplotlib.pyplot as plt
    corr = filtered.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        corr,
        annot=True,
        cmap='coolwarm',
        ax=ax,
        fmt='.2f',
        annot_kws={"size": 10}
    )
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    st.pyplot(fig)

st.download_button(
    label="Download filtered data as CSV",
    data=filtered.to_csv(index=False),
    file_name="filtered_customers.csv",
    mime="text/csv"
)

st.subheader("Customer Data Table")
st.dataframe(filtered)