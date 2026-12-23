import html
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Price AI | Product Price Optimization",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSET_DIR = BASE_DIR / "assets"

css_path = ASSET_DIR / "style.css"
if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


# =========================================================
# 2. SESSION STATE
# =========================================================
DEFAULTS = {
    "dataset": None,
    "filename": "No dataset loaded",
    "page": "Dashboard",
    "search_result": None,
    "search_query": "",
    "activity": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 3. GENERAL HELPERS
# =========================================================
def money(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"₹{float(value):,.2f}"


def number(value, decimals=0):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}"


def numeric_series(series):
    return pd.to_numeric(series, errors="coerce")


def numeric_median(series):
    values = numeric_series(series).dropna()
    return float(values.median()) if not values.empty else None


def numeric_mean(series):
    values = numeric_series(series).dropna()
    return float(values.mean()) if not values.empty else None


def numeric_sum(series):
    values = numeric_series(series).dropna()
    return float(values.sum()) if not values.empty else None


def add_activity(message):
    st.session_state.activity.insert(0, message)
    st.session_state.activity = st.session_state.activity[:8]


def normalize_name(value):
    return (
        str(value).strip().lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def find_column(df, candidates):
    lookup = {normalize_name(col): col for col in df.columns}
    for candidate in candidates:
        key = normalize_name(candidate)
        if key in lookup:
            return lookup[key]
    return None


def get_columns(df):
    """Detect common product-data column names."""
    return {
        "product": find_column(df, [
            "product_name", "product", "item_name", "product_title",
            "item", "name", "สินค้า",
        ]),
        "id": find_column(df, ["product_id", "sku", "item_id", "id"]),
        "cost": find_column(df, [
            "cost_price", "cost", "purchase_price", "unit_cost",
            "buying_price", "procurement_cost",
        ]),
        "price": find_column(df, [
            "current_price", "selling_price", "price", "sale_price",
            "unit_price", "retail_price",
        ]),
        "sales": find_column(df, [
            "units_sold", "sales", "quantity_sold", "sold_quantity",
            "quantity", "qty", "units",
        ]),
        "stock": find_column(df, [
            "stock_quantity", "stock", "inventory", "available_stock",
            "stock_level",
        ]),
        "category": find_column(df, [
            "category", "product_category", "type", "department",
        ]),
        "date": find_column(df, [
            "date", "order_date", "sale_date", "transaction_date",
            "month", "order_timestamp",
        ]),
        "competitor": find_column(df, [
            "competitor_price", "market_price",
            "competitor_selling_price", "market_average_price",
        ]),
        "demand": find_column(df, [
            "demand_index", "demand", "demand_score",
            "demand_level", "predicted_demand",
        ]),
        "discount": find_column(df, [
            "discount", "discount_percentage", "discount_percent",
        ]),
    }


def read_dataset(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file. Please upload CSV or Excel.")


def product_rows(df, columns, product_name):
    product_col = columns["product"]
    return df[
        df[product_col].astype(str).str.strip().str.casefold()
        == str(product_name).strip().casefold()
    ].copy()


# =========================================================
# 4. BASELINE PRICE RECOMMENDATION
# =========================================================
def calculate_recommendation(matches, columns):
    """
    Transparent deterministic baseline:
    - uses median historical cost/current/competitor prices
    - enforces a minimum 15% gross margin
    - does not claim to be a trained ML model
    """
    cost_col = columns["cost"]
    price_col = columns["price"]
    competitor_col = columns["competitor"]
    sales_col = columns["sales"]
    stock_col = columns["stock"]
    demand_col = columns["demand"]

    cost = numeric_median(matches[cost_col]) if cost_col else None
    current = numeric_median(matches[price_col]) if price_col else None
    competitor = numeric_median(matches[competitor_col]) if competitor_col else None
    sales = numeric_mean(matches[sales_col]) if sales_col else None
    stock = numeric_median(matches[stock_col]) if stock_col else None
    demand = numeric_mean(matches[demand_col]) if demand_col else None

    if cost is None or cost <= 0:
        raise ValueError("A valid positive cost price is required for this product.")

    minimum_margin = 0.15
    minimum_price = cost / (1 - minimum_margin)

    references = [
        value for value in (current, competitor)
        if value is not None and value > 0
    ]
    reference_price = sum(references) / len(references) if references else minimum_price
    recommended = max(minimum_price, reference_price)

    profit = recommended - cost
    margin = (profit / recommended) * 100 if recommended else None

    return {
        "cost": cost,
        "current": current,
        "competitor": competitor,
        "sales": sales,
        "stock": stock,
        "demand": demand,
        "minimum_price": minimum_price,
        "reference_price": reference_price,
        "recommended": recommended,
        "profit": profit,
        "margin": margin,
    }


def build_product_recommendations(df, columns):
    """Return one stable recommendation per distinct product."""
    if not columns["product"] or not columns["cost"]:
        return pd.DataFrame()

    names = (
        df[columns["product"]].dropna().astype(str).str.strip().unique().tolist()
    )
    rows = []

    for name in names:
        matches = product_rows(df, columns, name)
        try:
            result = calculate_recommendation(matches, columns)
        except (ValueError, TypeError):
            continue

        rows.append({
            "Product": name,
            "Current Price": result["current"],
            "Recommended Price": result["recommended"],
            "Price Difference": (
                result["recommended"] - result["current"]
                if result["current"] is not None else None
            ),
            "Cost Price": result["cost"],
            "Estimated Profit / Unit": result["profit"],
            "Gross Margin %": result["margin"],
            "Units Sold (Avg)": result["sales"],
            "Stock": result["stock"],
        })

    return pd.DataFrame(rows)


# =========================================================
# 5. DATA PREPARATION AND CHART HELPERS
# =========================================================
def chart_layout(fig, height=340):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=48, b=12),
        font=dict(family="Segoe UI", color="#ddd7ee"),
        title_font=dict(size=15, color="#ffffff"),
        legend_title_text="",
    )
    return fig


def make_revenue_data(df, columns):
    if not columns["price"] or not columns["sales"]:
        return None

    work = df.copy()
    work["_price"] = numeric_series(work[columns["price"]])
    work["_sales"] = numeric_series(work[columns["sales"]])
    work["_revenue"] = work["_price"] * work["_sales"]

    if columns["date"]:
        work["_date"] = pd.to_datetime(work[columns["date"]], errors="coerce")
        work = work.dropna(subset=["_date", "_revenue"])
        if not work.empty:
            work["_period"] = work["_date"].dt.to_period("M").astype(str)
            return (
                work.groupby("_period", as_index=False)["_revenue"]
                .sum()
                .rename(columns={"_period": "Month", "_revenue": "Revenue"})
            )

    return None


def make_category_sales(df, columns):
    if not columns["category"] or not columns["sales"]:
        return None

    work = pd.DataFrame({
        "Category": df[columns["category"]].fillna("Unknown").astype(str),
        "Units Sold": numeric_series(df[columns["sales"]]),
    }).dropna(subset=["Units Sold"])

    if work.empty:
        return None
    return (
        work.groupby("Category", as_index=False)["Units Sold"]
        .sum()
        .sort_values("Units Sold", ascending=False)
    )


def make_top_products(df, columns):
    if not columns["product"] or not columns["sales"]:
        return None

    work = pd.DataFrame({
        "Product": df[columns["product"]].fillna("Unknown").astype(str),
        "Units Sold": numeric_series(df[columns["sales"]]),
    }).dropna(subset=["Units Sold"])

    if work.empty:
        return None
    return (
        work.groupby("Product", as_index=False)["Units Sold"]
        .sum()
        .nlargest(10, "Units Sold")
        .sort_values("Units Sold", ascending=True)
    )


def make_price_demand(df, columns):
    if not columns["price"] or not columns["demand"]:
        return None

    work = pd.DataFrame({
        "Price": numeric_series(df[columns["price"]]),
        "Demand": numeric_series(df[columns["demand"]]),
    }).dropna()

    return work if not work.empty else None


def generate_excel_report(df, columns):
    output = BytesIO()
    report = df.copy()

    recommendations = build_product_recommendations(df, columns)
    if not recommendations.empty:
        mapping = recommendations.set_index("Product")["Recommended Price"]
        report["Recommended_Selling_Price"] = (
            report[columns["product"]].astype(str).map(mapping)
        )
        if columns["cost"]:
            cost_values = numeric_series(report[columns["cost"]])
            report["Estimated_Gross_Profit_Per_Unit"] = (
                report["Recommended_Selling_Price"] - cost_values
            )
            report["Estimated_Gross_Margin_Percent"] = (
                report["Estimated_Gross_Profit_Per_Unit"]
                / report["Recommended_Selling_Price"] * 100
            )

    summary = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Unique Products",
            "Recommendation Method",
            "Minimum Gross Margin",
            "Live Market Data",
        ],
        "Value": [
            len(df),
            df[columns["product"]].nunique() if columns["product"] else "Unavailable",
            "Deterministic baseline pricing rule",
            "15%",
            "Not connected",
        ],
    })

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        report.to_excel(writer, sheet_name="Pricing_Report", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        if not recommendations.empty:
            recommendations.to_excel(
                writer, sheet_name="Product_Recommendations", index=False
            )

    output.seek(0)
    return output.getvalue()


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================
PAGES = [
    "Dashboard",
    "Upload Dataset",
    "AI Analysis",
    "Price Optimization",
    "Product Search",
    "Market Trends",
    "Product Performance",
    "Reports",
]
ICONS = {
    "Dashboard": "▦",
    "Upload Dataset": "⇧",
    "AI Analysis": "✧",
    "Price Optimization": "◇",
    "Product Search": "⌕",
    "Market Trends": "↗",
    "Product Performance": "◈",
    "Reports": "▤",
}

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">✦</div>
            <div>
                <div class="brand-name">PriceAI</div>
                <div class="brand-subtitle">SMART PRICING SYSTEM</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### MAIN MENU")

    for page_name in PAGES:
        if st.button(
            f"{ICONS[page_name]}  {page_name}",
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if st.session_state.page == page_name else "secondary",
        ):
            st.session_state.page = page_name
            st.rerun()

    st.markdown("---")
    status_text = "Dataset Loaded" if st.session_state.dataset is not None else "Waiting for Dataset"
    st.markdown(
        f"""
        <div class="sidebar-status">
            <span class="status-dot"></span>{status_text}
            <div class="sidebar-small">PriceAI Analytics Workspace</div>
        </div>
        <div class="sidebar-footer">
            <div class="footer-symbol">✦</div>
            <b>PriceAI Intelligence</b>
            <p>Data-driven pricing decisions</p>
            <small>Python 3.12 · Analytics</small>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 7. TOP HEADER AND GLOBAL UPLOADER
# =========================================================
header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown('<div class="welcome">WELCOME TO PRICEAI</div>', unsafe_allow_html=True)
    st.markdown(
        '<h1 class="main-heading">Product Price Optimization</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-heading">Analyze products. Understand demand. Make smarter pricing decisions.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    status_label = "DATASET CONNECTED" if st.session_state.dataset is not None else "AWAITING DATA"
    st.markdown(
        f'<div class="top-status"><span class="status-dot"></span>{status_label}</div>',
        unsafe_allow_html=True,
    )

with st.expander("＋ Upload or Change Product Dataset", expanded=False):
    uploaded_file = st.file_uploader(
        "Choose your product dataset",
        type=["csv", "xlsx", "xls"],
        key="dataset_uploader",
    )
    if uploaded_file is not None:
        if st.button("Analyze Uploaded Dataset", type="primary", key="load_dataset"):
            try:
                with st.spinner("Loading and analyzing your dataset..."):
                    new_df = read_dataset(uploaded_file)
                    if new_df.empty:
                        st.error("The uploaded file contains no records.")
                    else:
                        st.session_state.dataset = new_df
                        st.session_state.filename = uploaded_file.name
                        st.session_state.search_result = None
                        st.session_state.search_query = ""
                        add_activity(f"Loaded dataset: {uploaded_file.name}")
                        st.success(f"Loaded {len(new_df):,} records successfully.")
                        st.rerun()
            except Exception as error:
                st.error(f"Dataset loading error: {error}")


# =========================================================
# 8. LOAD SAMPLE DATASET IF AVAILABLE
# =========================================================
if st.session_state.dataset is None:
    sample_excel = DATA_DIR / "sample_product_sales_dataset.xlsx"
    sample_csv = DATA_DIR / "sample_product_sales_dataset.csv"
    try:
        if sample_excel.exists():
            st.session_state.dataset = pd.read_excel(sample_excel)
            st.session_state.filename = sample_excel.name
        elif sample_csv.exists():
            st.session_state.dataset = pd.read_csv(sample_csv)
            st.session_state.filename = sample_csv.name
    except Exception as error:
        st.error(f"Sample dataset error: {error}")

df = st.session_state.dataset
page = st.session_state.page

if df is None:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-icon">⇧</div>
            <h2>Welcome to your pricing workspace</h2>
            <p>Upload an Excel or CSV dataset to begin.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if df.empty:
    st.error("The active dataset is empty. Upload a valid dataset.")
    st.stop()

columns = get_columns(df)
recommendations = build_product_recommendations(df, columns)


# =========================================================
# 9. DASHBOARD - SIX KPIs AND FOUR CHARTS
# =========================================================
if page == "Dashboard":
    st.markdown("### Business Overview")
    st.caption(f"Active dataset: {st.session_state.filename}")

    total_products = (
        int(df[columns["product"]].nunique())
        if columns["product"] else len(df)
    )
    total_records = len(df)
    total_units = numeric_sum(df[columns["sales"]]) if columns["sales"] else None

    revenue_total = None
    if columns["price"] and columns["sales"]:
        revenue_total = numeric_sum(
            numeric_series(df[columns["price"]])
            * numeric_series(df[columns["sales"]])
        )

    average_price = numeric_mean(df[columns["price"]]) if columns["price"] else None

    estimated_profit_total = None
    if columns["cost"] and columns["price"] and columns["sales"]:
        unit_profit = (
            numeric_series(df[columns["price"]])
            - numeric_series(df[columns["cost"]])
        )
        estimated_profit_total = numeric_sum(
            unit_profit * numeric_series(df[columns["sales"]])
        )

    optimized_count = len(recommendations) if not recommendations.empty else None

    kpis = [
        ("TOTAL PRODUCTS", number(total_products), "▦", "Unique products in dataset"),
        ("TOTAL REVENUE", money(revenue_total), "₹", "Price × units sold"),
        ("UNITS SOLD", number(total_units), "↗", "Total recorded quantity"),
        ("AVERAGE PRICE", money(average_price), "◇", "Mean selling price"),
        ("ESTIMATED PROFIT", money(estimated_profit_total), "✦", "Historical gross estimate"),
        ("OPTIMIZABLE PRODUCTS", number(optimized_count), "◎", "Products with valid cost data"),
    ]

    metric_cols = st.columns(3)
    for index, (label, value, icon, description) in enumerate(kpis):
        with metric_cols[index % 3]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-top">
                        <span>{label}</span>
                        <span class="metric-icon">{icon}</span>
                    </div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-description">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Business Intelligence")
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown("#### Monthly Revenue Trend")
        revenue_data = make_revenue_data(df, columns)
        if revenue_data is not None and not revenue_data.empty:
            fig = px.area(
                revenue_data, x="Month", y="Revenue",
                markers=True, title="Revenue over time",
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        else:
            st.info("Monthly revenue chart needs date, selling price and units sold columns.")

    with chart_right:
        st.markdown("#### Category-wise Sales")
        category_data = make_category_sales(df, columns)
        if category_data is not None:
            fig = px.bar(
                category_data, x="Category", y="Units Sold",
                color="Units Sold", title="Units sold by category",
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        else:
            st.info("Category sales chart needs category and units sold columns.")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("#### Top 10 Best-Selling Products")
        top_data = make_top_products(df, columns)
        if top_data is not None:
            fig = px.bar(
                top_data, x="Units Sold", y="Product",
                orientation="h", title="Top products by units sold",
            )
            st.plotly_chart(chart_layout(fig, 390), use_container_width=True)
        else:
            st.info("Top products chart needs product name and units sold columns.")

    with chart_right:
        st.markdown("#### Price vs Demand Analysis")
        demand_data = make_price_demand(df, columns)
        if demand_data is not None:
            fig = px.scatter(
                demand_data, x="Price", y="Demand",
                title="Selling price compared with demand",
                opacity=0.75,
            )
            st.plotly_chart(chart_layout(fig, 390), use_container_width=True)
        else:
            st.info("Price vs demand chart needs selling price and demand columns.")

    st.markdown("### AI Price Optimization Overview")
    if not recommendations.empty:
        display = recommendations.head(10).copy()
        for col in ["Current Price", "Recommended Price", "Price Difference",
                    "Estimated Profit / Unit"]:
            display[col] = display[col].map(money)
        display["Gross Margin %"] = recommendations.head(10)["Gross Margin %"].map(
            lambda x: f"{x:.1f}%" if pd.notna(x) else "N/A"
        )
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("Recommendations need detected product-name and cost-price columns.")

    st.markdown("### Recent Activity")
    if st.session_state.activity:
        for activity in st.session_state.activity[:5]:
            st.markdown(f"- {html.escape(activity)}")
    else:
        st.caption("No recent activity in this session yet.")

    st.caption(
        "Pricing recommendations are deterministic baseline estimates, not trained ML predictions. "
        "Live competitor data is not connected."
    )


# =========================================================
# 10. UPLOAD DATASET PAGE
# =========================================================
elif page == "Upload Dataset":
    st.markdown("### Dataset Management")
    st.success(f"Current Dataset: {st.session_state.filename}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", len(df.columns))
    c3.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    st.markdown("#### Dataset Preview")
    st.dataframe(df.head(30), use_container_width=True, hide_index=True)

    st.markdown("#### Automatically Detected Columns")
    detected = pd.DataFrame([
        {"Field": key.title(), "Detected Dataset Column": value or "Not detected"}
        for key, value in columns.items()
    ])
    st.dataframe(detected, use_container_width=True, hide_index=True)

    missing_required = []
    if not columns["product"]:
        missing_required.append("Product name")
    if not columns["cost"]:
        missing_required.append("Cost price")
    if missing_required:
        st.warning(
            "Pricing recommendation requires these columns: "
            + ", ".join(missing_required)
            + ". Rename the relevant columns to common names such as product_name and cost_price."
        )


# =========================================================
# 11. AI ANALYSIS PAGE
# =========================================================
elif page == "AI Analysis":
    st.markdown("### Dataset Analysis")

    st.markdown("#### Data Quality Overview")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", f"{len(df.columns):,}")
    c.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    st.markdown("#### Missing Values by Column")
    missing = df.isnull().sum().rename_axis("Column").reset_index(name="Missing Values")
    missing["Missing %"] = (missing["Missing Values"] / max(len(df), 1) * 100).round(2)
    st.dataframe(missing, use_container_width=True, hide_index=True)

    st.markdown("#### Statistical Summary")
    try:
        st.dataframe(df.describe(include="all").T, use_container_width=True)
    except Exception as error:
        st.warning(f"Could not create statistical summary: {error}")

    st.markdown("#### Data Type Information")
    types = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Values": df.notna().sum().values,
    })
    st.dataframe(types, use_container_width=True, hide_index=True)


# =========================================================
# 12. PRICE OPTIMIZATION PAGE
# =========================================================
elif page == "Price Optimization":
    st.markdown("### Product Price Optimization")
    if not columns["product"] or not columns["cost"]:
        st.error("Product name and cost price columns are required for price optimization.")
    else:
        if recommendations.empty:
            st.warning("No products have valid positive cost prices.")
        else:
            st.caption("The table uses a consistent baseline rule and historical median values.")
            table = recommendations.copy()
            st.dataframe(
                table.style.format({
                    "Current Price": "₹{:,.2f}",
                    "Recommended Price": "₹{:,.2f}",
                    "Price Difference": "₹{:,.2f}",
                    "Cost Price": "₹{:,.2f}",
                    "Estimated Profit / Unit": "₹{:,.2f}",
                    "Gross Margin %": "{:.2f}%",
                    "Units Sold (Avg)": "{:,.1f}",
                    "Stock": "{:,.0f}",
                }, na_rep="N/A"),
                use_container_width=True,
                hide_index=True,
            )

            product_options = recommendations["Product"].tolist()
            selected = st.selectbox("Inspect a product", product_options)
            if st.button("View Recommendation Details", type="primary"):
                matches = product_rows(df, columns, selected)
                result = calculate_recommendation(matches, columns)
                st.session_state.search_result = result
                st.session_state.search_query = selected
                add_activity(f"Viewed price recommendation: {selected}")
                st.rerun()

            if (
                st.session_state.search_result is not None
                and st.session_state.search_query in product_options
            ):
                result = st.session_state.search_result
                st.markdown(f"#### {html.escape(st.session_state.search_query)}")
                x1, x2, x3 = st.columns(3)
                x1.metric("Recommended Price", money(result["recommended"]))
                x2.metric("Estimated Profit / Unit", money(result["profit"]))
                x3.metric("Gross Margin", f'{result["margin"]:.2f}%')


# =========================================================
# 13. PRODUCT SEARCH PAGE
# =========================================================
elif page == "Product Search":
    st.markdown("### 🔎 Product Price Recommendation")
    st.write("Enter the exact product name to calculate a consistent recommended selling price.")

    if not columns["product"]:
        st.error("Product name column was not detected.")
    elif not columns["cost"]:
        st.error("A cost price column is required to calculate a recommendation.")
    else:
        with st.form("product_search_form"):
            query = st.text_input(
                "Search Product",
                placeholder="Example: Wireless Mouse",
            )
            search_button = st.form_submit_button(
                "✦ Find Recommended Selling Price",
                use_container_width=True,
            )

        if search_button:
            st.session_state.search_result = None
            st.session_state.search_query = query.strip()

            if not query.strip():
                st.warning("Please enter a product name.")
            else:
                with st.spinner("Analyzing product and calculating recommendation..."):
                    matches = product_rows(df, columns, query)
                    if matches.empty:
                        st.error("Product not found. Check the exact product name.")
                    else:
                        try:
                            st.session_state.search_result = calculate_recommendation(
                                matches, columns
                            )
                            add_activity(f"Searched product: {query.strip()}")
                        except ValueError as error:
                            st.error(str(error))

        result = st.session_state.search_result
        if result is not None and st.session_state.search_query:
            st.success(f"Recommendation generated for {st.session_state.search_query}")

            st.markdown("#### Product Information")
            p1, p2, p3 = st.columns(3)
            p1.metric("Cost Price", money(result["cost"]))
            p2.metric("Current Selling Price", money(result["current"]))
            p3.metric("Competitor Price", money(result["competitor"]))

            st.markdown(
                f"""
                <div style="
                    background:linear-gradient(120deg,#241746,#422574);
                    border:1px solid #9364ee;border-radius:18px;
                    padding:28px;text-align:center;margin:15px 0;">
                    <div style="color:#c5a9ff;font-size:14px;letter-spacing:1px;">
                        RECOMMENDED SELLING PRICE
                    </div>
                    <div style="color:white;font-size:42px;font-weight:800;margin:14px;">
                        {money(result["recommended"])}
                    </div>
                    <div style="color:#e0d2ff;">
                        Estimated Gross Profit Per Unit:
                        <b>{money(result["profit"])}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Pricing Performance")
            a, b, c = st.columns(3)
            a.metric("Gross Profit / Unit", money(result["profit"]))
            b.metric("Gross Profit Margin", f'{result["margin"]:.2f}%')
            c.metric(
                "Historical Average Sales",
                f'{result["sales"]:.1f} units' if result["sales"] is not None else "N/A",
            )

            if result["stock"] is not None:
                st.info(f'Available Stock: {result["stock"]:,.0f} units')

            with st.expander("How was this recommendation calculated?"):
                st.write(f"Minimum price for 15% gross margin: **{money(result['minimum_price'])}**")
                st.write(f"Reference price from available current/competitor data: **{money(result['reference_price'])}**")
                st.write(f"Final recommended price: **{money(result['recommended'])}**")

            st.caption(
                "This is a preliminary deterministic rule-based estimate, not an ML-trained "
                "optimal price. Live competitor prices are not fetched by this version."
            )


# =========================================================
# 14. MARKET TRENDS PAGE
# =========================================================
elif page == "Market Trends":
    st.markdown("### Market Trends Analysis")
    st.info(
        "This page analyzes historical information present in your uploaded dataset. "
        "Live competitor prices require a connected market-data provider."
    )

    if columns["competitor"]:
        competitor_values = numeric_series(df[columns["competitor"]]).dropna()
        if not competitor_values.empty:
            a, b, c = st.columns(3)
            a.metric("Average Competitor Price", money(competitor_values.mean()))
            b.metric("Minimum Competitor Price", money(competitor_values.min()))
            c.metric("Maximum Competitor Price", money(competitor_values.max()))
        else:
            st.warning("Competitor price column has no usable numeric values.")
    else:
        st.warning("Competitor price information is unavailable in this dataset.")

    if columns["date"] and columns["sales"]:
        trend = df.copy()
        trend["_date"] = pd.to_datetime(trend[columns["date"]], errors="coerce")
        trend["_sales"] = numeric_series(trend[columns["sales"]])
        trend = trend.dropna(subset=["_date", "_sales"])
        if not trend.empty:
            trend["_month"] = trend["_date"].dt.to_period("M").astype(str)
            trend = trend.groupby("_month", as_index=False)["_sales"].sum()
            trend.columns = ["Month", "Units Sold"]
            fig = px.line(trend, x="Month", y="Units Sold", markers=True,
                          title="Historical Monthly Sales Trend")
            st.plotly_chart(chart_layout(fig), use_container_width=True)
    else:
        st.info("Historical sales trend needs date and units sold columns.")

    if columns["price"] and columns["competitor"]:
        comparison = pd.DataFrame({
            "Selling Price": numeric_series(df[columns["price"]]),
            "Competitor Price": numeric_series(df[columns["competitor"]]),
        }).dropna()
        if not comparison.empty:
            fig = px.scatter(
                comparison, x="Selling Price", y="Competitor Price",
                title="Your Price vs Competitor Price",
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)


# =========================================================
# 15. PRODUCT PERFORMANCE PAGE
# =========================================================
elif page == "Product Performance":
    st.markdown("### Product Performance")
    if not columns["product"]:
        st.error("Product name column is required for product performance analysis.")
    elif not columns["sales"]:
        st.error("Units sold column is required for product performance analysis.")
    else:
        top_data = make_top_products(df, columns)
        if top_data is not None:
            best = top_data.sort_values("Units Sold", ascending=False)
            st.markdown("#### Best-Selling Products")
            st.dataframe(best, use_container_width=True, hide_index=True)

            fig = px.bar(
                best.head(10).sort_values("Units Sold"),
                x="Units Sold", y="Product", orientation="h",
                title="Top 10 Products by Units Sold",
            )
            st.plotly_chart(chart_layout(fig, 400), use_container_width=True)

        if columns["stock"]:
            stock_data = pd.DataFrame({
                "Product": df[columns["product"]].astype(str),
                "Stock": numeric_series(df[columns["stock"]]),
            }).dropna()
            if not stock_data.empty:
                stock_summary = stock_data.groupby("Product", as_index=False)["Stock"].median()
                st.markdown("#### Stock Overview")
                st.dataframe(
                    stock_summary.sort_values("Stock"),
                    use_container_width=True,
                    hide_index=True,
                )

        if columns["category"]:
            category_sales = make_category_sales(df, columns)
            if category_sales is not None:
                st.markdown("#### Category Performance")
                st.dataframe(category_sales, use_container_width=True, hide_index=True)


# =========================================================
# 16. REPORTS PAGE
# =========================================================
elif page == "Reports":
    st.markdown("### Reports Center")
    st.success(f"Dataset ready: {st.session_state.filename}")

    a, b = st.columns(2)
    a.metric("Total Product Records", f"{len(df):,}")
    b.metric("Unique Products", f"{df[columns['product']].nunique():,}"
             if columns["product"] else "Unavailable")

    if columns["cost"] and columns["product"]:
        try:
            report_data = generate_excel_report(df, columns)
            st.download_button(
                "⬇ Download Complete Excel Pricing Report",
                data=report_data,
                file_name="AI_Product_Price_Optimization_Report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except Exception as error:
            st.error(f"Excel report generation failed: {error}")
    else:
        st.warning("Product name and cost price columns are required for the pricing report.")

    st.download_button(
        "Download Original Dataset as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="product_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )


# =========================================================
# 17. FOOTER
# =========================================================
st.markdown(
    """
    <div class="bottom-footer">
        PRICEAI · SMART PRODUCT PRICE OPTIMIZATION SYSTEM
    </div>
    """,
    unsafe_allow_html=True,
)
