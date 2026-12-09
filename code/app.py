
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="E-commerce Analytics",
    page_icon="📊",
    layout="wide"
)

# =====================================
# 2. MODERN LIGHT DESIGN
# =====================================

st.markdown("""
<style>
    .stApp {
        background-color: #F7F9FC;
    }

    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
    }

    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #172B4D;
    }

    .subtitle {
        color: #7A869A;
        font-size: 14px;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E8EDF3;
    }

    h2, h3 {
        color: #172B4D;
    }
</style>
""", unsafe_allow_html=True)


# =====================================
# 3. LOAD DATA
# =====================================

@st.cache_data
def load_data(file):
    return pd.read_csv(file)


st.sidebar.title("📊 E-commerce Analytics")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

# LOAD DATA

BASE_DIR = Path(__file__).resolve().parent

@st.cache_data
def load_data(file):
    return pd.read_csv(file)



try:
    if uploaded_file is not None:
        raw_df = load_data(uploaded_file)
    else:
        raw_df = load_data(BASE_DIR / "orders_cleaned.csv")

except FileNotFoundError:
    st.error("orders_cleaned.csv faylı tapılmadı!")
    st.stop()

required_columns = [
    "order_id", "order_date", "customer_age",
    "city", "category", "quantity", "unit_price",
    "payment_method", "delivery_days", "rating"
]

missing_columns = set(required_columns) - set(raw_df.columns)

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

# Preserve original data for audit
df = raw_df.copy()

# =====================================
# 4. DATA CLEANING
# =====================================

df = df.drop_duplicates().copy()

# Date conversion
df["order_date"] = pd.to_datetime(
    df["order_date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

# Price conversion
df["unit_price"] = (
    df["unit_price"]
    .astype("string")
    .str.strip()
    .str.replace(" AZN", "", regex=False)
    .str.replace(",", ".", regex=False)
)

df["unit_price"] = pd.to_numeric(
    df["unit_price"],
    errors="coerce"
)

# Numeric columns
for col in [
    "customer_age", "quantity",
    "delivery_days", "rating"
]:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

# Invalid values
df.loc[
    (df["customer_age"] < 18) |
    (df["customer_age"] > 100),
    "customer_age"
] = np.nan

df.loc[
    df["unit_price"] <= 0,
    "unit_price"
] = np.nan

df.loc[
    df["quantity"] <= 0,
    "quantity"
] = np.nan

df.loc[
    df["delivery_days"] < 0,
    "delivery_days"
] = np.nan

df.loc[
    (df["rating"] < 1) |
    (df["rating"] > 5),
    "rating"
] = np.nan

# Text standardization
for col in ["city", "category", "payment_method"]:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
    )

df["city"] = df["city"].str.title()

df["city"] = df["city"].replace({
    "Baki": "Baku",
    "Gence": "Ganja",
    "Sumqayit": "Sumgait"
})

df["category"] = df["category"].str.title()

df["payment_method"] = (
    df["payment_method"].str.lower()
)

df["payment_method"] = df["payment_method"].replace({
    "card": "Card",
    "cod": "Cash on Delivery",
    "cash": "Cash on Delivery",
    "cash_on_delivery": "Cash on Delivery",
    "cash on delivery": "Cash on Delivery",
    "online transfer": "Online Transfer",
    "wallet": "Wallet"
})

# Missing categorical values are kept visible
for col in ["city", "category", "payment_method"]:
    df[col] = df[col].fillna("Unknown")

# Revenue
df["revenue"] = (
    df["quantity"] * df["unit_price"]
)

# Time columns
df["month"] = df["order_date"].dt.to_period("M").astype(str)

df["year"] = df["order_date"].dt.year

# Age groups
df["age_group"] = np.select(
    [
        df["customer_age"].between(18, 25),
        df["customer_age"].between(26, 35),
        df["customer_age"].between(36, 50),
        df["customer_age"] > 50
    ],
    [
        "18-25",
        "26-35",
        "36-50",
        "50+"
    ],
    default="Unknown"
)

df["region_type"] = np.where(
    df["city"] == "Baku",
    "Baku",
    "Regions"
)

# =====================================
# 5. SIDEBAR FILTERS
# =====================================

st.sidebar.divider()
st.sidebar.subheader("Filters")

valid_dates = df["order_date"].dropna()

if valid_dates.empty:
    st.error("Tarix məlumatları düzgün oxunmayıb.")
    st.stop()

date_range = st.sidebar.date_input(
    "Order Date",
    value=(
        valid_dates.min().date(),
        valid_dates.max().date()
    ),
    min_value=valid_dates.min().date(),
    max_value=valid_dates.max().date()
)

cities = sorted(df["city"].unique())

selected_cities = st.sidebar.multiselect(
    "City",
    cities,
    default=cities
)

categories = sorted(df["category"].unique())

selected_categories = st.sidebar.multiselect(
    "Category",
    categories,
    default=categories
)

payments = sorted(df["payment_method"].unique())

selected_payments = st.sidebar.multiselect(
    "Payment Method",
    payments,
    default=payments
)

# Apply filters
filtered = df[
    df["city"].isin(selected_cities) &
    df["category"].isin(selected_categories) &
    df["payment_method"].isin(selected_payments)
].copy()

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range

    filtered = filtered[
        filtered["order_date"].dt.date.between(
            start_date, end_date
        )
    ]

# =====================================
# 6. HEADER
# =====================================

st.markdown(
    '<div class="main-title">E-commerce Sales Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Sales performance and customer analytics</div>',
    unsafe_allow_html=True
)

st.write("")

# =====================================
# 7. KPI CALCULATIONS
# =====================================

total_revenue = filtered["revenue"].sum()

total_orders = filtered["order_id"].nunique()

order_revenue = (
    filtered.groupby("order_id")["revenue"]
    .sum(min_count=1)
)

average_order_value = order_revenue.mean()

average_rating = filtered["rating"].mean()

# =====================================
# 8. KPI CARDS
# =====================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"₼ {total_revenue:,.2f}"
)

col2.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col3.metric(
    "Average Order Value",
    f"₼ {average_order_value:,.2f}"
    if pd.notna(average_order_value)
    else "N/A"
)

col4.metric(
    "Average Rating",
    f"{average_rating:.2f}/5"
    if pd.notna(average_rating)
    else "N/A"
)

st.divider()

# =====================================
# 9. TABS
# =====================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview",
    "Sales Analysis",
    "Geography",
    "Delivery",
    "Customers",
    "Data Quality"
])

# =====================================
# TAB 1 - OVERVIEW
# =====================================

with tab1:

    st.subheader("Monthly Sales Performance")

    monthly = filtered.groupby("month").agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique")
    ).reset_index()

    monthly = monthly[monthly["month"] != "NaT"]

    fig = px.line(
        monthly,
        x="month",
        y="revenue",
        markers=True,
        title="Monthly Revenue",
        template="plotly_white"
    )

    fig.update_traces(
        line_color="#4776E6"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        monthly,
        x="month",
        y="orders",
        title="Monthly Orders",
        template="plotly_white"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Sales Summary")

    st.dataframe(
        monthly,
        use_container_width=True,
        hide_index=True
    )

# =====================================
# TAB 2 - SALES ANALYSIS
# =====================================

with tab2:

    st.subheader("Category Performance")

    category_data = filtered.groupby("category").agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique"),
        quantity=("quantity", "sum")
    ).reset_index()

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            category_data.sort_values("revenue"),
            x="revenue",
            y="category",
            orientation="h",
            title="Revenue by Category",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            category_data.sort_values("orders"),
            x="orders",
            y="category",
            orientation="h",
            title="Orders by Category",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        category_data.sort_values(
            "revenue", ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

# =====================================
# TAB 3 - GEOGRAPHICAL ANALYSIS
# =====================================

with tab3:

    st.subheader("City Performance")

    city_data = filtered.groupby("city").agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique")
    )

    city_data["average_check"] = (
        city_data["revenue"] / city_data["orders"]
    )

    city_data["order_share"] = (
        city_data["orders"] /
        city_data["orders"].sum() * 100
    )

    city_data = city_data.reset_index()

    fig = px.bar(
        city_data.sort_values("revenue"),
        x="city",
        y="revenue",
        title="Revenue by City",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("City Metrics")

    st.dataframe(
        city_data.sort_values(
            "revenue", ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    baku_share = city_data.loc[
        city_data["city"] == "Baku",
        "order_share"
    ]

    if not baku_share.empty:
        st.metric(
            "Baku Order Share",
            f"{baku_share.iloc[0]:.2f}%"
        )

# =====================================
# TAB 4 - DELIVERY ANALYSIS
# =====================================

with tab4:

    st.subheader("Delivery Performance")

    delivery_data = filtered.groupby("city").agg(
        average_delivery=("delivery_days", "mean")
    ).reset_index()

    fig = px.bar(
        delivery_data,
        x="city",
        y="average_delivery",
        title="Average Delivery Days by City",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    region_data = filtered.groupby("region_type").agg(
        average_delivery=("delivery_days", "mean")
    ).reset_index()

    st.subheader("Baku vs Regions")

    st.dataframe(
        region_data,
        use_container_width=True,
        hide_index=True
    )

    region_values = region_data.set_index("region_type")[
        "average_delivery"
    ]

    if {"Baku", "Regions"}.issubset(region_values.index):
        difference = (
            region_values["Regions"] -
            region_values["Baku"]
        )

        st.metric(
            "Delivery Difference",
            f"{difference:.2f} days"
        )

    st.subheader("Delivery Days vs Rating")

    valid_rating = filtered.dropna(
        subset=["delivery_days", "rating"]
    )

    fig = px.scatter(
        valid_rating,
        x="delivery_days",
        y="rating",
        opacity=0.5,
        trendline="ols",
        title="Delivery Time vs Customer Rating",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    if len(valid_rating) >= 2:
        corr = valid_rating[
            ["delivery_days", "rating"]
        ].corr().iloc[0, 1]

        st.metric(
            "Correlation",
            f"{corr:.3f}"
        )

# =====================================
# TAB 5 - CUSTOMER ANALYSIS
# =====================================

with tab5:

    st.subheader("Customer Age Groups")

    age_data = filtered[
        filtered["age_group"] != "Unknown"
    ].copy()

    age_analysis = age_data.groupby(
        "age_group",
        observed=True
    ).agg(
        orders=("order_id", "nunique"),
        revenue=("revenue", "sum")
    ).reset_index()

    age_order_revenue = (
        age_data.groupby(
            ["age_group", "order_id"],
            observed=True
        )["revenue"]
        .sum(min_count=1)
        .reset_index()
    )

    age_aov = (
        age_order_revenue.groupby("age_group")["revenue"]
        .mean()
        .rename("average_order_value")
    )

    age_analysis = age_analysis.merge(
        age_aov,
        on="age_group",
        how="left"
    )

    st.dataframe(
        age_analysis,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        age_analysis,
        x="age_group",
        y="revenue",
        title="Revenue by Age Group",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category Preference by Age")

    age_category = pd.crosstab(
        age_data["age_group"],
        age_data["category"]
    )

    fig = px.imshow(
        age_category,
        text_auto=True,
        aspect="auto",
        title="Age Group vs Category",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Payment Preference by Age")

    age_payment = pd.crosstab(
        age_data["age_group"],
        age_data["payment_method"],
        normalize="index"
    ) * 100

    fig = px.bar(
        age_payment,
        barmode="stack",
        title="Payment Method by Age Group",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================
# TAB 6 - DATA QUALITY
# =====================================

with tab6:

    st.subheader("Data Quality Audit")

    audit = pd.DataFrame({
        "Column": raw_df.columns,
        "Missing Values": raw_df.isnull().sum().values,
        "Missing %": (
            raw_df.isnull().mean().values * 100
        ).round(2),
        "Data Type": raw_df.dtypes.astype(str).values
    })

    st.dataframe(
        audit,
        use_container_width=True,
        hide_index=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Rows",
        f"{len(raw_df):,}"
    )

    col2.metric(
        "Exact Duplicates",
        f"{raw_df.duplicated().sum():,}"
    )

    col3.metric(
        "Cleaned Rows",
        f"{len(df):,}"
    )

    st.subheader("Missing Values")

    missing = raw_df.isnull().sum()

    missing = missing[missing > 0]

    if not missing.empty:

        fig = px.bar(
            x=missing.index,
            y=missing.values,
            labels={
                "x": "Column",
                "y": "Missing Count"
            },
            title="Missing Values by Column",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.success("No missing values in original data.")

    st.subheader("Cleaned Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    csv = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Download Cleaned CSV",
        data=csv,
        file_name="orders_cleaned.csv",
        mime="text/csv"
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "E-commerce EDA Dashboard | Python • Pandas • Streamlit • Plotly"
)
