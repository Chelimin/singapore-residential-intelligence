import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SG Residential Intelligence",
    page_icon="🏙️",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.title("Singapore Residential Market Intelligence")
st.caption("Private residential market | Singapore | URA public data")


# ============================================================
# 2. HELPERS
# ============================================================

def standardise_columns(df):
    """Strip whitespace and standardise column names."""
    df.columns = df.columns.str.strip().str.lower()
    return df


def quarter_order(value):
    """Convert a YYYY-Qn label into a sortable integer."""
    if pd.isna(value):
        return -1

    value = str(value).strip().upper().replace(" ", "")
    value = value.replace("Q", "-Q") if "-Q" not in value else value

    try:
        year, quarter = value.split("-Q")
        quarter_number = int(quarter)
        if quarter_number not in (1, 2, 3, 4):
            return -1
        return int(year) * 4 + quarter_number
    except (ValueError, AttributeError):
        return -1


def require_columns(df, required, dataset_name):
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required column(s): "
            + ", ".join(missing)
        )


def safe_int(value):
    if pd.isna(value):
        return 0
    return int(value)


def format_psf(value):
    if pd.isna(value):
        return "N/A"
    return f"S${value:,.0f}"


# ============================================================
# 3. LOAD AND CLEAN DATA
# ============================================================

@st.cache_data
def load_data():
    price_path = DATA_DIR / "price_index.csv"
    transaction_path = DATA_DIR / "transaction_volumes.csv"
    property_path = DATA_DIR / "property_transactions.csv"
    developer_path = DATA_DIR / "developer_sales.csv"

    price = standardise_columns(pd.read_csv(price_path))
    transactions = standardise_columns(pd.read_csv(transaction_path))
    property_transactions = standardise_columns(pd.read_csv(property_path))
    developer_sales = standardise_columns(pd.read_csv(developer_path))

    require_columns(
        price,
        ["quarter", "property_type", "index"],
        "price_index.csv",
    )
    require_columns(
        transactions,
        ["quarter", "type_of_sale", "sale_status", "units"],
        "transaction_volumes.csv",
    )
    require_columns(
        property_transactions,
        [
            "contract_date",
            "market_segment",
            "area_type",
            "type_of_sale",
            "psf",
            "no_of_units",
            "project",
        ],
        "property_transactions.csv",
    )
    require_columns(
        developer_sales,
        [
            "month",
            "project",
            "street",
            "district",
            "developer",
            "market_segment",
            "median_psf",
            "total_project_units",
            "launched_to_date",
            "sold_to_date",
            "launched_in_month",
            "sold_in_month",
        ],
        "developer_sales.csv",
    )

    # Numeric fields
    price["index"] = pd.to_numeric(price["index"], errors="coerce")
    transactions["units"] = pd.to_numeric(
        transactions["units"], errors="coerce"
    )

    for column in ["psf", "no_of_units"]:
        property_transactions[column] = pd.to_numeric(
            property_transactions[column], errors="coerce"
        )

    # Dates
    property_transactions["contract_date"] = pd.to_datetime(
        property_transactions["contract_date"], errors="coerce"
    )
    developer_sales["month"] = pd.to_datetime(
        developer_sales["month"], errors="coerce"
    )

    # Clean market-level data
    price = price.dropna(subset=["quarter", "property_type", "index"]).copy()
    transactions = transactions.dropna(
        subset=["quarter", "type_of_sale", "sale_status", "units"]
    ).copy()

    price["quarter"] = price["quarter"].astype(str).str.strip()
    transactions["quarter"] = transactions["quarter"].astype(str).str.strip()

    # Clean transaction-level data
    property_transactions = property_transactions.dropna(
        subset=[
            "contract_date",
            "market_segment",
            "area_type",
            "type_of_sale",
            "psf",
        ]
    ).copy()

    property_transactions = property_transactions[
        property_transactions["psf"] > 0
    ].copy()

    if "no_of_units" not in property_transactions.columns:
        property_transactions["no_of_units"] = 1

    property_transactions["no_of_units"] = (
        property_transactions["no_of_units"].fillna(1)
    )

    property_transactions["quarter_key"] = (
        property_transactions["contract_date"]
        .dt.to_period("Q")
        .astype(str)
        .str.replace("Q", "-Q", regex=False)
    )

    # Ensure text fields used in grouping and filtering are clean
    for column in [
        "project",
        "street",
        "market_segment",
        "area_type",
        "type_of_sale",
    ]:
        if column in property_transactions.columns:
            property_transactions[column] = (
                property_transactions[column].astype("string").str.strip()
            )

    # Developer sales numeric fields
    developer_numeric_columns = [
        "median_psf",
        "lowest_psf",
        "highest_psf",
        "total_project_units",
        "launched_to_date",
        "sold_to_date",
        "launched_in_month",
        "sold_in_month",
        "launched_unsold_units",
    ]

    for column in developer_numeric_columns:
        if column in developer_sales.columns:
            developer_sales[column] = pd.to_numeric(
                developer_sales[column], errors="coerce"
            )

    # Optional fields: create them if absent
    for column in ["lowest_psf", "highest_psf"]:
        if column not in developer_sales.columns:
            developer_sales[column] = pd.NA

    if "launched_unsold_units" not in developer_sales.columns:
        developer_sales["launched_unsold_units"] = (
            developer_sales["launched_to_date"]
            - developer_sales["sold_to_date"]
        )

    # Treat zero PSF values as unavailable
    price_columns = ["median_psf", "lowest_psf", "highest_psf"]
    developer_sales[price_columns] = developer_sales[price_columns].mask(
        developer_sales[price_columns].eq(0)
    )

    # Fill numeric activity fields for aggregation
    for column in [
        "total_project_units",
        "launched_to_date",
        "sold_to_date",
        "launched_in_month",
        "sold_in_month",
        "launched_unsold_units",
    ]:
        developer_sales[column] = developer_sales[column].fillna(0)

    developer_sales = developer_sales.dropna(
        subset=["month", "project", "market_segment"]
    ).copy()

    developer_sales["quarter_key"] = (
        developer_sales["month"]
        .dt.to_period("Q")
        .astype(str)
        .str.replace("Q", "-Q", regex=False)
    )

    for column in ["project", "street", "developer", "market_segment"]:
        developer_sales[column] = (
            developer_sales[column].astype("string").str.strip()
        )

    return price, transactions, property_transactions, developer_sales


try:
    (
        price,
        transactions,
        property_transactions,
        developer_sales,
    ) = load_data()
except FileNotFoundError as error:
    st.error(
        f"Could not find a required CSV file: {error}. "
        "Check that all four CSV files are inside the project's data folder."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load the datasets: {error}")
    st.stop()


# ============================================================
# 4. PREPARE DATA AND SIDEBAR FILTERS
# ============================================================

price["quarter_order"] = price["quarter"].apply(quarter_order)
transactions["quarter_order"] = transactions["quarter"].apply(quarter_order)

price = price[price["quarter_order"] >= 0].sort_values("quarter_order")
transactions = transactions[
    transactions["quarter_order"] >= 0
].sort_values("quarter_order")

st.sidebar.header("Market Filters")

property_types = sorted(price["property_type"].dropna().unique().tolist())
if not property_types:
    st.error("No property types were found in price_index.csv.")
    st.stop()

default_property_index = (
    property_types.index("All Residential")
    if "All Residential" in property_types
    else 0
)

selected_property = st.sidebar.selectbox(
    "Property type",
    property_types,
    index=default_property_index,
)

sale_types = sorted(transactions["type_of_sale"].dropna().unique().tolist())
selected_sales = st.sidebar.multiselect(
    "Type of sale",
    sale_types,
    default=sale_types,
)

area_types = sorted(
    property_transactions["area_type"].dropna().unique().tolist()
)
if not area_types:
    st.error("No area types were found in property_transactions.csv.")
    st.stop()

default_area_index = (
    area_types.index("Strata") if "Strata" in area_types else 0
)

selected_area_type = st.sidebar.selectbox(
    "Property area basis",
    area_types,
    index=default_area_index,
)

quarters = sorted(
    transactions["quarter"].dropna().unique().tolist(),
    key=quarter_order,
)

if not quarters:
    st.error("No reporting quarters found in transaction_volumes.csv.")
    st.stop()

quarter_labels = quarters
latest_quarter_order = quarter_order(quarter_labels[-1])
default_start_order = latest_quarter_order - 4
default_start_index = next(
    (i for i, q in enumerate(quarter_labels) if quarter_order(q) >= default_start_order),
    0,
)

selected_start_quarter = st.sidebar.selectbox(
    "Start quarter",
    quarter_labels,
    index=default_start_index,
    key="reporting_start_quarter",
)
selected_end_quarter = st.sidebar.selectbox(
    "End quarter",
    quarter_labels,
    index=len(quarter_labels) - 1,
    key="reporting_end_quarter",
)

start_order = quarter_order(selected_start_quarter)
end_order = quarter_order(selected_end_quarter)
if start_order > end_order:
    st.sidebar.warning("Start quarter is after end quarter. The selected range will be reversed.")
    start_order, end_order = end_order, start_order

visible_quarters = [
    q for q in quarters
    if start_order <= quarter_order(q) <= end_order
]

st.sidebar.divider()

if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
    st.rerun()


# ============================================================
# 5. APPLY FILTERS
# ============================================================

filtered_price = price[
    (price["property_type"] == selected_property)
    & (price["quarter"].isin(visible_quarters))
].copy()

filtered_transactions = transactions[
    (transactions["type_of_sale"].isin(selected_sales))
    & (transactions["quarter"].isin(visible_quarters))
].copy()

property_filtered = property_transactions[
    (property_transactions["area_type"] == selected_area_type)
    & (property_transactions["type_of_sale"].isin(selected_sales))
    & (property_transactions["quarter_key"].isin(visible_quarters))
].copy()


# ============================================================
# 6. DASHBOARD NAVIGATION
# ============================================================

# Make tabs visually distinct and easier to recognise as clickable.
st.markdown(
    """
    <style>
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        border: 1px solid #9aa6b2;
        border-radius: 8px 8px 0 0;
        background-color: #eef2f6;
        padding: 0.55rem 1rem;
        margin-right: 0.25rem;
        font-weight: 600;
        color: #263746;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background-color: #dce7f1;
        border-color: #536b82;
        color: #102a43;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #d0e2f2;
        border-color: #486581;
        border-bottom: 3px solid #1f5f99;
        color: #102a43;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        gap: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

(
    tab_overview,
    tab_transactions,
    tab_projects,    tab_developer,
    tab_new_launch,
    tab_data,
) = st.tabs(
    [
        "📊 Market Overview",
        "📈 Transaction Analysis",
        "🏙️ Project Intelligence",
        "🏗️ Developer Sales",
        "🚀 New Launch Intelligence",
        "📁 Data & Methodology",
    ]
)


# ============================================================
# TAB 1 — MARKET OVERVIEW
# ============================================================

with tab_overview:
    st.header("Market Overview")
    st.subheader("Market at a glance")

    latest_price_data = filtered_price.sort_values("quarter_order")
    latest_transaction_data = filtered_transactions.sort_values(
        "quarter_order"
    )

    latest_index = None
    latest_index_quarter = "No data"
    price_change_qoq = None
    price_change_yoy = None

    if not latest_price_data.empty:
        latest_price_row = latest_price_data.iloc[-1]
        latest_index = latest_price_row["index"]
        latest_index_quarter = latest_price_row["quarter"]

        # Calculate QoQ and YoY changes using the full price-index
        # history, irrespective of the sidebar reporting-period filter.
        full_price_history = price[
            price["property_type"] == selected_property
        ].sort_values("quarter_order")
        latest_order = latest_price_row["quarter_order"]

        previous_q = full_price_history[
            full_price_history["quarter_order"] == latest_order - 1
        ]
        previous_y = full_price_history[
            full_price_history["quarter_order"] == latest_order - 4
        ]

        if not previous_q.empty and previous_q.iloc[-1]["index"] != 0:
            price_change_qoq = (
                latest_index / previous_q.iloc[-1]["index"] - 1
            ) * 100

        if not previous_y.empty and previous_y.iloc[-1]["index"] != 0:
            price_change_yoy = (
                latest_index / previous_y.iloc[-1]["index"] - 1
            ) * 100

    latest_transaction_quarter = "No data"
    latest_units = 0
    new_sales = 0

    if not latest_transaction_data.empty:
        latest_transaction_quarter = latest_transaction_data.iloc[-1][
            "quarter"
        ]
        latest_order = latest_transaction_data.iloc[-1]["quarter_order"]

        latest_quarter_transactions = latest_transaction_data[
            latest_transaction_data["quarter_order"] == latest_order
        ]

        latest_units = latest_quarter_transactions["units"].sum()
        new_sales = latest_quarter_transactions.loc[
            latest_quarter_transactions["type_of_sale"] == "New Sale",
            "units",
        ].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Latest price index",
        f"{latest_index:.1f}" if latest_index is not None else "N/A",
        (
            f"{price_change_qoq:+.2f}% QoQ | {price_change_yoy:+.2f}% YoY"
            if price_change_qoq is not None and price_change_yoy is not None
            else (
                f"{price_change_qoq:+.2f}% QoQ"
                if price_change_qoq is not None
                else (f"{price_change_yoy:+.2f}% YoY" if price_change_yoy is not None else None)
            )
        ),
    )
    c2.metric("Latest transaction volume", f"{latest_units:,.0f}")
    c3.metric("Developer new sales", f"{new_sales:,.0f}")
    c4.metric("Selected property segment", selected_property)

    st.caption(
        f"Price index period: {latest_index_quarter} | "
        f"Transaction period: {latest_transaction_quarter}"
    )

    st.divider()
    st.subheader("Private Residential Property Price Index")

    if not filtered_price.empty:
        fig_price = px.line(
            filtered_price,
            x="quarter",
            y="index",
            markers=True,
            title=f"Price index – {selected_property}",
        )
        fig_price.update_layout(
            xaxis_title="Quarter",
            yaxis_title="URA price index",
            hovermode="x unified",
        )
        st.plotly_chart(fig_price, use_container_width=True)
    else:
        st.info("No price index data for this selection.")

    st.subheader("Residential Transaction Activity")

    if not filtered_transactions.empty:
        transaction_chart = (
            filtered_transactions.groupby(
                ["quarter", "type_of_sale"], as_index=False
            )["units"]
            .sum()
        )

        fig_sales = px.bar(
            transaction_chart,
            x="quarter",
            y="units",
            color="type_of_sale",
            barmode="group",
            title="Transaction volumes by type of sale",
        )
        fig_sales.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Number of units",
            hovermode="x unified",
        )
        st.plotly_chart(fig_sales, use_container_width=True)
    else:
        st.info("No transaction data for this selection.")

    st.subheader("Transaction Status")

    if not filtered_transactions.empty:
        # Exclude missing/placeholder status labels such as "NA"/"na".
        status_transactions = filtered_transactions[
            filtered_transactions["sale_status"].notna()
            & (filtered_transactions["sale_status"].astype(str).str.strip() != "")
            & (~filtered_transactions["sale_status"].astype(str).str.strip().str.lower().isin(["na", "n/a", "nan"]))
        ].copy()

        status_chart = (
            status_transactions.groupby(
                ["quarter", "sale_status"], as_index=False
            )["units"]
            .sum()
        )

        fig_status = px.area(
            status_chart,
            x="quarter",
            y="units",
            color="sale_status",
            title="Transactions by completion status",
        )
        fig_status.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Number of units",
        )
        st.plotly_chart(fig_status, use_container_width=True)
    else:
        st.info("No transaction-status data for this selection.")


# ============================================================
# TAB 2 — TRANSACTION ANALYSIS
# ============================================================

with tab_transactions:
    st.header("Transaction-Level Market Analysis")
    st.caption(
        "Based on individual URA private residential transaction records. "
        "Median PSF is not a quality-adjusted price index."
    )

    if property_filtered.empty:
        st.info("No transaction-level records match the selected filters.")
    else:
        psf_summary = (
            property_filtered.groupby(
                ["quarter_key", "market_segment"], as_index=False
            )
            .agg(
                median_psf=("psf", "median"),
                transaction_records=("psf", "size"),
                units=("no_of_units", "sum"),
            )
        )

        psf_summary["quarter_order"] = psf_summary["quarter_key"].apply(
            quarter_order
        )
        psf_summary = psf_summary.sort_values("quarter_order")

        latest_transaction_date = property_filtered["contract_date"].max()
        latest_psf_quarter = str(
            latest_transaction_date.to_period("Q")
        ).replace("Q", "-Q")

        psf_summary["quarter_status"] = psf_summary["quarter_key"].apply(
            lambda q: (
                "Latest quarter (may be partial)"
                if q == latest_psf_quarter
                else "Earlier quarter"
            )
        )

        latest_psf = psf_summary[
            psf_summary["quarter_key"] == latest_psf_quarter
        ]

        st.subheader("Latest quarterly median PSF")

        if not latest_psf.empty:
            kpi_columns = st.columns(3)
            for i, segment in enumerate(["CCR", "RCR", "OCR"]):
                segment_data = latest_psf[
                    latest_psf["market_segment"] == segment
                ]
                if not segment_data.empty:
                    value = segment_data.iloc[0]["median_psf"]
                    kpi_columns[i].metric(
                        segment, format_psf(value), latest_psf_quarter
                    )
                else:
                    kpi_columns[i].metric(segment, "N/A")

        st.subheader(f"Quarterly Median PSF – {selected_area_type} Properties")

        fig_psf = px.line(
            psf_summary,
            x="quarter_key",
            y="median_psf",
            color="market_segment",
            markers=True,
            hover_data=[
                "transaction_records",
                "units",
                "quarter_status",
            ],
            title="Median transaction PSF by market segment",
        )
        fig_psf.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Median PSF (S$)",
            hovermode="x unified",
            legend_title="Market segment",
        )
        fig_psf.update_xaxes(
            categoryorder="array",
            categoryarray=sorted(
                psf_summary["quarter_key"].unique(),
                key=quarter_order,
            ),
        )
        st.plotly_chart(fig_psf, use_container_width=True)

        st.subheader("Transaction Activity by Market Segment")

        volume_summary = (
            property_filtered.groupby(
                ["quarter_key", "market_segment"], as_index=False
            )
            .agg(
                transaction_records=("psf", "size"),
                units=("no_of_units", "sum"),
            )
        )
        volume_summary["quarter_order"] = volume_summary[
            "quarter_key"
        ].apply(quarter_order)
        volume_summary = volume_summary.sort_values("quarter_order")

        fig_volume = px.bar(
            volume_summary,
            x="quarter_key",
            y="units",
            color="market_segment",
            barmode="group",
            hover_data=["transaction_records"],
            title="Number of transacted units by region",
        )
        fig_volume.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Number of units",
            hovermode="x unified",
        )
        fig_volume.update_xaxes(
            categoryorder="array",
            categoryarray=sorted(
                volume_summary["quarter_key"].unique(),
                key=quarter_order,
            ),
        )
        st.plotly_chart(fig_volume, use_container_width=True)

        with st.expander("View quarterly PSF analysis data"):
            st.dataframe(
                psf_summary[
                    [
                        "quarter_key",
                        "market_segment",
                        "median_psf",
                        "transaction_records",
                        "units",
                        "quarter_status",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            f"Latest transaction quarter in the filtered records: "
            f"{latest_psf_quarter}. It may be incomplete. "
            "Transaction records and units are reported separately."
        )


# ============================================================
# TAB 3 — PROJECT INTELLIGENCE
# ============================================================

with tab_projects:
    st.header("Project-Level Market Intelligence")
    st.caption(
        "Development-level analysis based on URA transaction records. "
        "Rankings reflect the selected filters and reporting period."
    )

    project_data = property_filtered.copy()

    segment_options = ["All segments"] + sorted(
        project_data["market_segment"].dropna().unique().tolist()
    )

    selected_project_segment = st.selectbox(
        "Market segment for project analysis",
        segment_options,
        key="project_segment_filter",
    )

    if selected_project_segment != "All segments":
        project_data = project_data[
            project_data["market_segment"] == selected_project_segment
        ].copy()

    # Remove generic or blank project labels from named development analysis.
    project_data["project"] = project_data["project"].astype("string").str.strip()
    project_data = project_data[
        project_data["project"].notna()
        & (project_data["project"] != "")
        & (project_data["project"].str.upper() != "NAN")
        & (
            project_data["project"].str.upper()
            != "LANDED HOUSING DEVELOPMENT"
        )
    ].copy()

    if project_data.empty:
        st.info(
            "No named project records match the selected filters. "
            "Try changing the area type, sale type or reporting period."
        )
    else:
        project_summary = (
            project_data.groupby("project", as_index=False)
            .agg(
                median_psf=("psf", "median"),
                average_psf=("psf", "mean"),
                transaction_records=("psf", "size"),
                units_sold=("no_of_units", "sum"),
                latest_transaction=("contract_date", "max"),
            )
        )
        project_summary["latest_transaction"] = (
            project_summary["latest_transaction"].dt.strftime("%b %Y")
        )

        st.subheader("Project Market Overview")
        total_projects = project_summary["project"].nunique()
        total_project_units = project_summary["units_sold"].sum()
        total_project_records = project_summary["transaction_records"].sum()
        overall_median_psf = project_data["psf"].median()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Projects analysed", f"{total_projects:,}")
        k2.metric("Units transacted", f"{total_project_units:,.0f}")
        k3.metric("Transaction records", f"{total_project_records:,.0f}")
        k4.metric("Overall median PSF", format_psf(overall_median_psf))

        st.subheader("Most Active Residential Projects")
        st.caption("Ranked by total units transacted during the selected period.")

        top_active = project_summary.sort_values(
            ["units_sold", "transaction_records"],
            ascending=False,
        ).head(10)

        fig_active = px.bar(
            top_active.sort_values("units_sold"),
            x="units_sold",
            y="project",
            orientation="h",
            hover_data=[
                "transaction_records",
                "median_psf",
                "latest_transaction",
            ],
            title="Top 10 projects by units transacted",
        )
        fig_active.update_layout(
            xaxis_title="Units transacted",
            yaxis_title="",
            height=600,
        )
        st.plotly_chart(fig_active, use_container_width=True)

        st.subheader("Highest Median PSF Projects")
        st.caption(
            "Only projects with at least 5 transaction records are included "
            "to reduce the impact of small samples."
        )

        eligible_projects = project_summary[
            project_summary["transaction_records"] >= 5
        ].copy()

        top_psf = eligible_projects.sort_values(
            "median_psf", ascending=False
        ).head(10)

        if not top_psf.empty:
            fig_top_psf = px.bar(
                top_psf.sort_values("median_psf"),
                x="median_psf",
                y="project",
                orientation="h",
                hover_data=["transaction_records", "units_sold"],
                title="Top 10 projects by median transaction PSF",
            )
            fig_top_psf.update_layout(
                xaxis_title="Median PSF (S$)",
                yaxis_title="",
                height=600,
            )
            st.plotly_chart(fig_top_psf, use_container_width=True)
        else:
            st.info(
                "There are no projects with at least 5 transaction records "
                "under the current filters."
            )

        st.subheader("Individual Project Price Trend")
        project_options = sorted(
            project_summary["project"].dropna().unique().tolist()
        )

        selected_project = st.selectbox(
            "Select a development",
            project_options,
            key="individual_project_selector",
        )

        selected_project_transactions = project_data[
            project_data["project"] == selected_project
        ].copy()

        project_trend = (
            selected_project_transactions.groupby(
                "quarter_key", as_index=False
            )
            .agg(
                median_psf=("psf", "median"),
                transaction_records=("psf", "size"),
                units_sold=("no_of_units", "sum"),
            )
        )
        project_trend["quarter_order"] = project_trend[
            "quarter_key"
        ].apply(quarter_order)
        project_trend = project_trend.sort_values("quarter_order")

        fig_project_trend = px.line(
            project_trend,
            x="quarter_key",
            y="median_psf",
            markers=True,
            hover_data=["transaction_records", "units_sold"],
            title=f"Quarterly median PSF – {selected_project}",
        )
        fig_project_trend.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Median PSF (S$)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_project_trend, use_container_width=True)




# ============================================================
# TAB 4 — DEVELOPER SALES
# ============================================================

with tab_developer:
    st.header("Developer Sales & Inventory Monitor")
    st.caption(
        "Primary residential market | Developer sales, launches "
        "and launched-but-unsold units"
    )

    dev_quarters = sorted(
        developer_sales["quarter_key"].dropna().unique().tolist(),
        key=quarter_order,
    )

    dev_visible_quarters = [
        q for q in dev_quarters
        if start_order <= quarter_order(q) <= end_order
    ]

    dev_data = developer_sales[
        developer_sales["quarter_key"].isin(dev_visible_quarters)
    ].copy()

    dev_segments = ["All segments"] + sorted(
        dev_data["market_segment"].dropna().unique().tolist()
    )

    selected_dev_segment = st.selectbox(
        "Developer sales market segment",
        dev_segments,
        key="developer_sales_segment",
    )

    if selected_dev_segment != "All segments":
        dev_data = dev_data[
            dev_data["market_segment"] == selected_dev_segment
        ].copy()

    if dev_data.empty:
        st.info("No developer-sales data is available for this selection.")
    else:
        monthly_dev = (
            dev_data.groupby("month", as_index=False)
            .agg(
                units_sold=("sold_in_month", "sum"),
                units_launched=("launched_in_month", "sum"),
            )
            .sort_values("month")
        )

        total_sold = dev_data["sold_in_month"].sum()
        total_launched = dev_data["launched_in_month"].sum()

        # Build a latest-record snapshot for each project, using all available
        # months (not just the selected reporting-period window).
        project_keys = ["project", "street", "district"]
        latest_projects_source = developer_sales.copy()

        if selected_dev_segment != "All segments":
            latest_projects_source = latest_projects_source[
                latest_projects_source["market_segment"] == selected_dev_segment
            ].copy()

        latest_projects_source = latest_projects_source.sort_values("month")
        latest_projects = (
            latest_projects_source.groupby(
                project_keys, dropna=False, as_index=False
            )
            .tail(1)
            .copy()
        )

        latest_snapshot_month = latest_projects["month"].max()

        launched_unsold_total = latest_projects[
            "launched_unsold_units"
        ].fillna(0).sum()
        launched_total = latest_projects["launched_to_date"].fillna(0).sum()
        sold_total_to_date = latest_projects["sold_to_date"].fillna(0).sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Developer units sold", f"{total_sold:,.0f}")
        col2.metric("Units launched", f"{total_launched:,.0f}")
        col3.metric(
            "Launched but unsold", f"{launched_unsold_total:,.0f}"
        )
        col4.metric(
            "Projects tracked",
            f"{latest_projects['project'].nunique():,}",
        )

        st.caption(
            "Sales and launches cover the selected dashboard period. "
            "The launched-unsold figure uses the latest available record "
            f"for each project, up to {latest_snapshot_month:%b %Y}. "
            "It excludes units not yet launched."
        )

        st.subheader("Monthly Developer Sales")
        fig_dev_sales = px.bar(
            monthly_dev,
            x="month",
            y="units_sold",
            title="Monthly units sold by developers",
            labels={"month": "Month", "units_sold": "Units sold"},
        )
        fig_dev_sales.update_layout(
            xaxis_title="Month",
            yaxis_title="Units sold",
            hovermode="x unified",
        )
        st.plotly_chart(fig_dev_sales, use_container_width=True)

        st.subheader("New Launches vs Developer Sales")
        monthly_comparison = monthly_dev.melt(
            id_vars="month",
            value_vars=["units_launched", "units_sold"],
            var_name="activity",
            value_name="units",
        )
        monthly_comparison["activity"] = monthly_comparison[
            "activity"
        ].map(
            {
                "units_launched": "Units launched",
                "units_sold": "Units sold",
            }
        )

        fig_launch_sales = px.bar(
            monthly_comparison,
            x="month",
            y="units",
            color="activity",
            barmode="group",
            title="Monthly launches compared with developer sales",
            labels={
                "month": "Month",
                "units": "Units",
                "activity": "Activity",
            },
        )
        st.plotly_chart(fig_launch_sales, use_container_width=True)

        st.subheader("Project Sales Performance")
        project_sales = (
            dev_data.groupby(
                [
                    "project",
                    "street",
                    "district",
                    "developer",
                    "market_segment",
                ],
                as_index=False,
                dropna=False,
            )
            .agg(
                units_sold=("sold_in_month", "sum"),
                units_launched=("launched_in_month", "sum"),
                median_psf=("median_psf", "median"),
            )
            .sort_values("units_sold", ascending=False)
        )

        snapshot_columns = project_keys + [
            "launched_unsold_units",
            "sold_to_date",
            "total_project_units",
        ]
        snapshot_for_merge = latest_projects[
            snapshot_columns
        ].drop_duplicates(subset=project_keys)

        project_sales = project_sales.merge(
            snapshot_for_merge,
            on=project_keys,
            how="left",
        )

        st.markdown("**Top 10 projects by developer sales**")
        st.dataframe(
            project_sales.head(10).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Individual Project Profile")
        project_options = sorted(
            dev_data["project"].dropna().unique().tolist()
        )

        if project_options:
            selected_dev_project = st.selectbox(
                "Select a project",
                project_options,
                key="developer_project_profile",
            )

            selected_dev_project_data = dev_data[
                dev_data["project"] == selected_dev_project
            ].sort_values("month")

            project_monthly = (
                selected_dev_project_data.groupby(
                    "month", as_index=False
                )
                .agg(
                    units_sold=("sold_in_month", "sum"),
                    median_psf=("median_psf", "median"),
                )
            )
            project_monthly["month_label"] = project_monthly["month"].dt.strftime("%b %Y")

            project_latest = latest_projects[
                latest_projects["project"] == selected_dev_project
            ]

            if not project_latest.empty:
                project_latest_row = project_latest.iloc[0]
                p1, p2, p3 = st.columns(3)
                p1.metric(
                    "Cumulative units sold",
                    f"{safe_int(project_latest_row['sold_to_date']):,}",
                )
                p2.metric(
                    "Launched but unsold",
                    f"{safe_int(project_latest_row['launched_unsold_units']):,}",
                )
                p3.metric(
                    "Total project units",
                    f"{safe_int(project_latest_row['total_project_units']):,}",
                )

            fig_project_sales = px.bar(
                project_monthly,
                x="month_label",
                y="units_sold",
                title=f"Monthly developer sales — {selected_dev_project}",
                labels={"month_label": "Month", "units_sold": "Units sold"},
            )
            fig_project_sales.update_xaxes(type="category", categoryorder="array", categoryarray=project_monthly["month_label"].tolist())
            st.plotly_chart(fig_project_sales, use_container_width=True)

            project_price_data = project_monthly[
                project_monthly["median_psf"].notna()
                & (project_monthly["median_psf"] > 0)
            ]

            if not project_price_data.empty:
                fig_project_psf = px.line(
                    project_price_data,
                    x="month_label",
                    y="median_psf",
                    markers=True,
                    title=f"Monthly median PSF — {selected_dev_project}",
                    labels={
                        "month_label": "Month",
                        "median_psf": "Median PSF (S$)",
                    },
                )
                fig_project_psf.update_xaxes(type="category", categoryorder="array", categoryarray=project_price_data["month_label"].tolist())
                st.plotly_chart(
                    fig_project_psf, use_container_width=True
                )
            else:
                st.info(
                    "No valid median PSF observations for this project."
                )
        else:
            st.info("No named projects are available for the selected segment.")

        with st.expander("Developer sales methodology"):
            st.markdown(
                """
                - Monthly developer sales are aggregated from the URA developer-sales dataset.
                - Monthly launches represent units launched during the month.
                - Cumulative sales and launches are project-level reported figures.
                - Launched but unsold units are cumulative launches less cumulative sales.
                - The latest available record for each project is used for the stock snapshot.
                - Units not yet launched are excluded from launched-but-unsold units.                - Monthly median PSF values of zero are treated as unavailable.
                - Monthly sales and launch figures are not annualised.
                """
            )


# ============================================================
# TAB 5 — NEW LAUNCH INTELLIGENCE
# ============================================================

with tab_new_launch:
    st.header("New Launch Intelligence")
    st.caption(
        "Project-level monitoring of take-up and launched stock, "
        "based on the developer-sales dataset."
    )

    # Cumulative project figures are taken from the latest available
    # monthly snapshot for each project.
    launch_segment_options = ["All segments"] + sorted(
        developer_sales["market_segment"].dropna().unique().tolist()
    )
    selected_launch_segment = st.selectbox(
        "Market segment",
        launch_segment_options,
        key="new_launch_segment",
    )

    launch_source = developer_sales.copy()
    if selected_launch_segment != "All segments":
        launch_source = launch_source[
            launch_source["market_segment"] == selected_launch_segment
        ].copy()

    launch_source = launch_source.dropna(
        subset=["month", "project"]
    ).copy()

    if launch_source.empty:
        st.info("No developer-sales records are available for this segment.")
    else:
        # Include developer and market segment in the identity key to
        # reduce accidental merging of similarly named projects.
        launch_keys = [
            "project", "street", "district", "developer", "market_segment"
        ]

        # Aggregate to one row per project-month. Cumulative fields use max,
        # not sum, because they are month-end snapshots.
        monthly_project = (
            launch_source.groupby(
                launch_keys + ["month"], as_index=False, dropna=False
            )
            .agg(
                launched_in_month=("launched_in_month", "sum"),
                sold_in_month=("sold_in_month", "sum"),
                launched_to_date=("launched_to_date", "max"),
                sold_to_date=("sold_to_date", "max"),
                launched_unsold_units=("launched_unsold_units", "max"),
                total_project_units=("total_project_units", "max"),
                median_psf=("median_psf", "median"),
                market_segment=("market_segment", "first"),
                developer=("developer", "first"),
            )
            .sort_values(launch_keys + ["month"])
        )

        # Recalculate launched-unsold stock from cumulative snapshots.
        # The source file may encode missing reported values as zero, so
        # relying on notna() would incorrectly preserve those zeros.
        monthly_project["calculated_unsold"] = (
            monthly_project["launched_to_date"]
            - monthly_project["sold_to_date"]
        )
        monthly_project["unsold_data_discrepancy"] = (
            monthly_project["launched_unsold_units"]
            != monthly_project["calculated_unsold"]
        )
        monthly_project["sold_exceeds_launched"] = (
            monthly_project["sold_to_date"] > monthly_project["launched_to_date"]
        )
        monthly_project["launched_exceeds_project_size"] = (
            monthly_project["launched_to_date"] > monthly_project["total_project_units"]
        )
        monthly_project["remaining_launched_stock"] = (
            monthly_project["calculated_unsold"].clip(lower=0)
        )

        # First month in which a project recorded launched units.
        first_launch = (
            monthly_project[monthly_project["launched_in_month"] > 0]
            .groupby(launch_keys, dropna=False)["month"]
            .min()
            .rename("first_launch_month")
            .reset_index()
        )

        latest_snapshot = (
            monthly_project.sort_values("month")
            .groupby(launch_keys, dropna=False, as_index=False)
            .tail(1)
            .copy()
            .merge(first_launch, on=launch_keys, how="left")
        )

        latest_dataset_month = monthly_project["month"].max()

        # Keep only projects with launched units. A project with zero launched
        # units cannot have a meaningful take-up rate.
        latest_snapshot = latest_snapshot[
            latest_snapshot["launched_to_date"] > 0
        ].copy()

        if latest_snapshot.empty:
            st.info("No projects with launched units were found in this segment.")
        else:
            latest_snapshot["take_up_rate_pct"] = (
                latest_snapshot["sold_to_date"]
                / latest_snapshot["launched_to_date"]
            ) * 100
            latest_snapshot["take_up_anomaly"] = (
                latest_snapshot["sold_to_date"] > latest_snapshot["launched_to_date"]
            )
            latest_snapshot["sales_since_launch_months"] = (
                (latest_snapshot["month"].dt.year - latest_snapshot["first_launch_month"].dt.year) * 12
                + latest_snapshot["month"].dt.month
                - latest_snapshot["first_launch_month"].dt.month
                + 1
            )
            latest_snapshot["average_monthly_sales_since_launch"] = (
                latest_snapshot["sold_to_date"]
                / latest_snapshot["sales_since_launch_months"].replace(0, pd.NA)
            )

            # Use each project's latest available snapshot, without a stale-snapshot classification.
            current_snapshot = latest_snapshot[
                ~latest_snapshot["take_up_anomaly"]
            ].copy()

            total_launched_stock = current_snapshot["launched_to_date"].sum()
            total_sold_stock = current_snapshot["sold_to_date"].sum()
            total_remaining_stock = current_snapshot["remaining_launched_stock"].sum()
            weighted_take_up = (
                total_sold_stock / total_launched_stock * 100
                if total_launched_stock > 0 else 0
            )
            latest_data_month = latest_snapshot["month"].max()

            st.caption(
                f"Latest dataset month: {latest_dataset_month:%b %Y}. "
                f"Portfolio totals use each project's latest available snapshot and exclude "
                "projects with sold units exceeding launched units."
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Current launched units", f"{total_launched_stock:,.0f}")
            k2.metric("Current sold units", f"{total_sold_stock:,.0f}")
            k3.metric("Weighted take-up", f"{weighted_take_up:.1f}%")
            with k3:
                st.caption("Total sold units ÷ total launched units across the included projects. Larger projects carry more weight.")
            k4.metric("Current launched-unsold", f"{total_remaining_stock:,.0f}")
            with st.expander("Review project data-quality exceptions"):
                quality_issues = latest_snapshot[
                    latest_snapshot["take_up_anomaly"]
                    | latest_snapshot["unsold_data_discrepancy"]
                    | latest_snapshot["launched_exceeds_project_size"]
                ].copy()
                if not quality_issues.empty:
                    st.markdown("**Project-level data-quality exceptions**")
                    st.dataframe(
                        quality_issues[
                            [
                                "project", "street", "district", "month",
                                "launched_to_date", "sold_to_date",
                                "launched_unsold_units", "calculated_unsold",
                                "sold_exceeds_launched",
                                "launched_exceeds_project_size",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                if quality_issues.empty:
                    st.success("No flagged project data-quality exceptions.");

            st.divider()
            st.subheader("Estimated Months to Sell Out")
            st.caption(
                "Estimated total sell-out duration = launched units divided by average monthly sales since launch. "
                "Ranked from fastest estimated sell-out to slowest. Projects with fewer than 10 launched units are excluded."
            )
            ranked_projects = current_snapshot[
                (current_snapshot["launched_to_date"] >= 10)
                & (~current_snapshot["take_up_anomaly"])
                & (current_snapshot["average_monthly_sales_since_launch"] > 0)
            ].copy()
            ranked_projects["estimated_sellout_months"] = (
                ranked_projects["launched_to_date"]
                / ranked_projects["average_monthly_sales_since_launch"]
            )
            velocity_top = ranked_projects.sort_values(
                "estimated_sellout_months", ascending=True
            ).head(10)

            if not velocity_top.empty:
                fig_velocity = px.bar(
                    velocity_top.sort_values("estimated_sellout_months", ascending=False),
                    x="estimated_sellout_months",
                    y="project",
                    orientation="h",
                    hover_data=["launched_to_date", "sold_to_date", "take_up_rate_pct", "average_monthly_sales_since_launch"],
                    title="10 projects with the fastest estimated sell-out duration",
                    labels={
                        "estimated_sellout_months": "Estimated months to sell out",
                        "project": "Project",
                    },
                )
                fig_velocity.update_layout(height=600)
                st.plotly_chart(fig_velocity, use_container_width=True)
            else:
                st.info("No eligible projects with sufficient sales history are available for the sell-out duration ranking.")

            st.divider()
            st.subheader("Remaining Launched Stock")
            stock_chart_data = ranked_projects.sort_values(
                "remaining_launched_stock", ascending=False
            ).head(10)
            fig_stock = px.bar(
                stock_chart_data.sort_values("remaining_launched_stock"),
                x="remaining_launched_stock",
                y="project",
                orientation="h",
                hover_data=["launched_to_date", "sold_to_date", "take_up_rate_pct"],
                title="Top 10 projects by remaining launched stock",
                labels={"remaining_launched_stock": "Remaining launched units", "project": "Project"},
            )
            fig_stock.update_layout(height=600)
            st.plotly_chart(fig_stock, use_container_width=True)

            st.divider()
            st.subheader("Project-Level New Launch Scorecard")
            scorecard = latest_snapshot.copy()
            scorecard["launch_month"] = scorecard["first_launch_month"].dt.strftime("%b %Y")
            scorecard = scorecard.rename(
                columns={
                    "project": "Project",
                    "street": "Street",
                    "district": "District",
                    "market_segment": "Market Segment",
                    "developer": "Developer",
                    "first_launch_month": "First Launch Month",
                    "launched_to_date": "Launched Units",
                    "sold_to_date": "Sold Units",
                    "remaining_launched_stock": "Remaining Launched Stock",
                    "take_up_rate_pct": "Take-up Rate (%)",
                    "average_monthly_sales_since_launch": "Average Monthly Sales Since Launch",
                    "median_psf": "Latest Median PSF (S$)",
                    "month": "Snapshot Month",
                }
            )
            score_columns = [
                "Project", "Street", "District", "Market Segment", "Developer",
                "First Launch Month", "Launched Units", "Sold Units",
                "Remaining Launched Stock", "Take-up Rate (%)",
                "Average Monthly Sales Since Launch", "Latest Median PSF (S$)",
                "Snapshot Month",
            ]
            st.dataframe(
                scorecard[score_columns].sort_values("Take-up Rate (%)", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
            with st.expander("Definitions and methodology"):
                st.markdown(
                    """
                    - **Take-up rate:** cumulative units sold divided by cumulative units launched.
                    - **Remaining launched stock:** cumulative launched units less cumulative sold units; unlaunched units are excluded.
                    - **Weighted take-up:** total cumulative sold units divided by total cumulative launched units across the included projects; projects with more launched units have proportionally more influence.
                    - **Estimated months to sell out:** launched units divided by average monthly sales since launch. This is a simple extrapolation and assumes sales continue at the historical average rate.
                    - **Average monthly sales since launch:** cumulative units sold divided by the number of months from first recorded launch to the latest snapshot month.
                    - Cumulative project fields are treated as month-end snapshots and are not summed across months.
                    - Projects without a recorded month of new launches have no inferred launch date.
                    """
                )


# ============================================================
# TAB 5 — DATA & METHODOLOGY
# ============================================================

with tab_data:
    st.header("Data & Methodology")

    st.subheader("Underlying price index data")
    st.dataframe(
        filtered_price[
            ["quarter", "property_type", "index"]
        ].sort_values("quarter"),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Underlying transaction volume data")
    st.dataframe(
        filtered_transactions[
            ["quarter", "type_of_sale", "sale_status", "units"]
        ].sort_values("quarter"),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Transaction-level data sample")
    st.caption(
        "The table below shows up to 500 records after applying the selected "
        "area, sale-type and reporting-period filters."
    )
    st.dataframe(
        property_filtered.head(500),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download filtered transaction-level data",
        data=property_filtered.to_csv(index=False).encode("utf-8"),
        file_name="property_transactions_filtered.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Data sources and methodology")

    st.markdown(
        """
        - Source: URA public residential property statistics and the associated
          public datasets used to prepare this independent prototype.
        - Price index: quarterly private residential property price index.
        - Transaction volumes: quarterly units by type of sale and sale status.
        - Transaction-level analysis: individual private residential transaction
          records, grouped by quarter, market segment and area basis.
        - Median PSF is a descriptive transaction statistic and is not a
          quality-adjusted price index.
        - Price index changes are calculated against the previous available
          quarter in the selected data.
        - Transaction volume totals are calculated from the selected categories.
        - The latest quarter may be incomplete and should be interpreted with care.
        - Developer launched-but-unsold stock excludes units that have not
          yet been launched.
        """
    )

    st.caption(
        "Independent learning prototype. Not an official URA dashboard "
        "or regulatory assessment."
    )