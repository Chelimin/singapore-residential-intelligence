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

selected_period = st.sidebar.selectbox(
    "Reporting period",
    ["All available quarters", "Last 10 quarters", "Last 5 years"],
)

if selected_period == "Last 10 quarters":
    visible_quarters = quarters[-10:]
elif selected_period == "Last 5 years":
    visible_quarters = quarters[-20:]
else:
    visible_quarters = quarters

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

(
    tab_overview,
    tab_transactions,
    tab_projects,
    tab_developer,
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
    price_change = None

    if not latest_price_data.empty:
        latest_price_row = latest_price_data.iloc[-1]
        latest_index = latest_price_row["index"]
        latest_index_quarter = latest_price_row["quarter"]

        previous_prices = latest_price_data[
            latest_price_data["quarter_order"]
            < latest_price_row["quarter_order"]
        ]

        if not previous_prices.empty:
            previous_index = previous_prices.iloc[-1]["index"]
            if previous_index:
                price_change = (
                    latest_index / previous_index - 1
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
        f"{price_change:+.2f}% QoQ" if price_change is not None else None,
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
        status_chart = (
            filtered_transactions.groupby(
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
        ).head(15)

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
            title="Top 15 projects by units transacted",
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
        ).head(15)

        if not top_psf.empty:
            fig_top_psf = px.bar(
                top_psf.sort_values("median_psf"),
                x="median_psf",
                y="project",
                orientation="h",
                hover_data=["transaction_records", "units_sold"],
                title="Top 15 projects by median transaction PSF",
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

        st.subheader("Project Transaction Rankings")
        display_projects = project_summary.sort_values(
            "units_sold", ascending=False
        ).rename(
            columns={
                "project": "Project",
                "median_psf": "Median PSF (S$)",
                "average_psf": "Average PSF (S$)",
                "transaction_records": "Transaction Records",
                "units_sold": "Units Sold",
                "latest_transaction": "Latest Transaction",
            }
        )

        st.dataframe(
            display_projects,
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------------
    # PROJECT PERFORMANCE MONITOR
    # --------------------------------------------------------

    st.divider()
    st.header("Project Performance Monitor")
    st.caption(
        "Automated screening of project-level price momentum, "
        "sales momentum and low transaction activity."
    )

    if project_data.empty:
        st.info("No project records are available for monitoring.")
    else:
        monitor_data = project_data.copy()
        monitor_data["quarter_period"] = (
            monitor_data["contract_date"].dt.to_period("Q")
        )

        current_calendar_quarter = pd.Timestamp.today().to_period("Q")
        completed_quarters = sorted(
            q
            for q in monitor_data["quarter_period"].dropna().unique()
            if q < current_calendar_quarter
        )

        if len(completed_quarters) < 2:
            st.info(
                "At least two completed quarters are required "
                "to calculate project performance."
            )
        else:
            previous_quarter = completed_quarters[-2]
            latest_completed_quarter = completed_quarters[-1]
            previous_label = str(previous_quarter)
            latest_label = str(latest_completed_quarter)

            st.write(
                f"**Comparison period:** {previous_label} "
                f"versus {latest_label}"
            )

            quarterly_project = (
                monitor_data.groupby(
                    ["project", "quarter_period"], as_index=False
                )
                .agg(
                    median_psf=("psf", "median"),
                    transaction_records=("psf", "size"),
                    units_sold=("no_of_units", "sum"),
                )
            )

            previous_data = quarterly_project[
                quarterly_project["quarter_period"] == previous_quarter
            ].rename(
                columns={
                    "median_psf": "previous_median_psf",
                    "transaction_records": "previous_records",
                    "units_sold": "previous_units",
                }
            ).drop(columns="quarter_period")

            latest_data = quarterly_project[
                quarterly_project["quarter_period"] == latest_completed_quarter
            ].rename(
                columns={
                    "median_psf": "latest_median_psf",
                    "transaction_records": "latest_records",
                    "units_sold": "latest_units",
                }
            ).drop(columns="quarter_period")

            monitor = previous_data.merge(
                latest_data, on="project", how="outer"
            )

            for column in [
                "previous_records",
                "latest_records",
                "previous_units",
                "latest_units",
            ]:
                monitor[column] = monitor[column].fillna(0)

            valid_price_sample = (
                (monitor["previous_records"] >= 3)
                & (monitor["latest_records"] >= 3)
                & (monitor["previous_median_psf"] > 0)
            )

            monitor["price_change_pct"] = pd.NA
            monitor.loc[valid_price_sample, "price_change_pct"] = (
                monitor.loc[valid_price_sample, "latest_median_psf"]
                / monitor.loc[valid_price_sample, "previous_median_psf"]
                - 1
            ) * 100

            valid_sales_sample = monitor["previous_units"] > 0
            monitor["sales_change_pct"] = pd.NA
            monitor.loc[valid_sales_sample, "sales_change_pct"] = (
                monitor.loc[valid_sales_sample, "latest_units"]
                / monitor.loc[valid_sales_sample, "previous_units"]
                - 1
            ) * 100

            monitor["price_signal"] = "Insufficient data"
            monitor.loc[monitor["price_change_pct"] >= 5, "price_signal"] = "Rising"
            monitor.loc[monitor["price_change_pct"] <= -5, "price_signal"] = "Declining"
            monitor.loc[
                monitor["price_change_pct"].between(-5, 5),
                "price_signal",
            ] = "Stable"

            monitor["sales_signal"] = "Insufficient data"
            monitor.loc[
                monitor["sales_change_pct"] >= 50, "sales_signal"
            ] = "Accelerating"
            monitor.loc[
                monitor["sales_change_pct"] <= -50, "sales_signal"
            ] = "Slowing"
            monitor.loc[
                monitor["sales_change_pct"].between(-50, 50),
                "sales_signal",
            ] = "Stable"

            monitor["activity_alert"] = (
                (monitor["previous_records"] >= 5)
                & (
                    monitor["latest_units"]
                    <= monitor["previous_units"] * 0.25
                )
                & (monitor["latest_units"] <= 2)
            )

            def build_watchlist_reason(row):
                reasons = []
                if row["price_signal"] == "Rising":
                    reasons.append("Price rising >5%")
                elif row["price_signal"] == "Declining":
                    reasons.append("Price declining >5%")

                if row["sales_signal"] == "Accelerating":
                    reasons.append("Sales accelerating >50%")
                elif row["sales_signal"] == "Slowing":
                    reasons.append("Sales slowing >50%")

                if row["activity_alert"]:
                    reasons.append("Low recent activity")

                return "; ".join(reasons) if reasons else "No significant signal"

            monitor["watchlist_reason"] = monitor.apply(
                build_watchlist_reason, axis=1
            )

            rising_count = (monitor["price_signal"] == "Rising").sum()
            declining_count = (monitor["price_signal"] == "Declining").sum()
            slowing_count = (monitor["sales_signal"] == "Slowing").sum()
            low_activity_count = monitor["activity_alert"].sum()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Projects with rising PSF", f"{rising_count:,}")
            m2.metric("Projects with declining PSF", f"{declining_count:,}")
            m3.metric("Projects with slowing sales", f"{slowing_count:,}")
            m4.metric("Low activity alerts", f"{low_activity_count:,}")

            st.subheader("Project Price Momentum")
            price_momentum = monitor.dropna(
                subset=["price_change_pct"]
            ).copy()

            if not price_momentum.empty:
                price_momentum = price_momentum.sort_values(
                    "price_change_pct", ascending=False
                )
                chart_data = pd.concat(
                    [price_momentum.head(10), price_momentum.tail(10)]
                ).drop_duplicates(subset=["project"])

                fig_momentum = px.bar(
                    chart_data.sort_values("price_change_pct"),
                    x="price_change_pct",
                    y="project",
                    orientation="h",
                    color="price_change_pct",
                    color_continuous_midpoint=0,
                    hover_data=[
                        "previous_median_psf",
                        "latest_median_psf",
                        "previous_records",
                        "latest_records",
                    ],
                    title=(
                        f"Top price increases and decreases: "
                        f"{previous_label} to {latest_label}"
                    ),
                )
                fig_momentum.update_layout(
                    xaxis_title="Change in median PSF (%)",
                    yaxis_title="",
                    height=650,
                )
                st.plotly_chart(fig_momentum, use_container_width=True)
            else:
                st.info(
                    "Insufficient project transaction records "
                    "to calculate price momentum."
                )

            st.subheader("Projects with Low Recent Activity")
            low_activity = monitor[
                monitor["activity_alert"]
            ].sort_values("previous_units", ascending=False)

            if not low_activity.empty:
                st.dataframe(
                    low_activity[
                        [
                            "project",
                            "previous_units",
                            "latest_units",
                            "previous_records",
                            "latest_records",
                            "price_change_pct",
                        ]
                    ].rename(
                        columns={
                            "project": "Project",
                            "previous_units": f"Units ({previous_label})",
                            "latest_units": f"Units ({latest_label})",
                            "previous_records": "Previous records",
                            "latest_records": "Latest records",
                            "price_change_pct": "Median PSF change (%)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info(
                    "No projects met the current low-activity alert criteria."
                )

            st.subheader("Project Watchlist")
            watchlist = monitor[
                monitor["watchlist_reason"] != "No significant signal"
            ].copy()

            if not watchlist.empty:
                watchlist = watchlist.sort_values(
                    ["activity_alert", "previous_units"],
                    ascending=[False, False],
                )
                st.dataframe(
                    watchlist[
                        [
                            "project",
                            "previous_median_psf",
                            "latest_median_psf",
                            "price_change_pct",
                            "previous_units",
                            "latest_units",
                            "sales_change_pct",
                            "watchlist_reason",
                        ]
                    ].rename(
                        columns={
                            "project": "Project",
                            "previous_median_psf": "Previous median PSF",
                            "latest_median_psf": "Latest median PSF",
                            "price_change_pct": "PSF change (%)",
                            "previous_units": "Previous units",
                            "latest_units": "Latest units",
                            "sales_change_pct": "Sales change (%)",
                            "watchlist_reason": "Monitor signal",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No projects currently meet the watchlist criteria.")

            with st.expander("View all project monitoring results"):
                st.dataframe(
                    monitor.sort_values(
                        "latest_units", ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            st.caption(
                "Methodology: Price momentum requires at least 3 transaction "
                "records in each quarter. Sales momentum is calculated against "
                "the previous quarter's units. Low activity requires at least "
                "5 previous-quarter records and no more than 2 latest-quarter "
                "units, with latest units at 25% or less of the previous quarter. "
                "Signals are screening indicators, not forecasts."
            )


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

    if selected_period == "Last 10 quarters":
        dev_visible_quarters = dev_quarters[-10:]
    elif selected_period == "Last 5 years":
        dev_visible_quarters = dev_quarters[-20:]
    else:
        dev_visible_quarters = dev_quarters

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

        st.subheader("Launched but Unsold Units by Segment")
        unsold_by_segment = (
            latest_projects.groupby("market_segment", as_index=False)
            .agg(
                launched_unsold_units=("launched_unsold_units", "sum")
            )
            .sort_values("launched_unsold_units", ascending=False)
        )

        fig_unsold = px.bar(
            unsold_by_segment,
            x="market_segment",
            y="launched_unsold_units",
            title="Launched but unsold units by market segment",
            labels={
                "market_segment": "Market segment",
                "launched_unsold_units": "Launched but unsold units",
            },
        )
        st.plotly_chart(fig_unsold, use_container_width=True)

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

        st.markdown("**Top 15 projects by developer sales**")
        st.dataframe(
            project_sales.head(15).reset_index(drop=True),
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
                x="month",
                y="units_sold",
                title=f"Monthly developer sales — {selected_dev_project}",
                labels={"month": "Month", "units_sold": "Units sold"},
            )
            st.plotly_chart(fig_project_sales, use_container_width=True)

            project_price_data = project_monthly[
                project_monthly["median_psf"].notna()
                & (project_monthly["median_psf"] > 0)
            ]

            if not project_price_data.empty:
                fig_project_psf = px.line(
                    project_price_data,
                    x="month",
                    y="median_psf",
                    markers=True,
                    title=f"Monthly median PSF — {selected_dev_project}",
                    labels={
                        "month": "Month",
                        "median_psf": "Median PSF (S$)",
                    },
                )
                st.plotly_chart(
                    fig_project_psf, use_container_width=True
                )
            else:
                st.info(
                    "No valid median PSF observations for this project."
                )
        else:
            st.info("No named projects are available for the selected segment.")

        st.download_button(
            label="Download developer sales data",
            data=dev_data.to_csv(index=False).encode("utf-8"),
            file_name="developer_sales_filtered.csv",
            mime="text/csv",
        )

        with st.expander("Developer sales methodology"):
            st.markdown(
                """
                - Monthly developer sales are aggregated from the URA developer-sales dataset.
                - Monthly launches represent units launched during the month.
                - Cumulative sales and launches are project-level reported figures.
                - Launched but unsold units are cumulative launches less cumulative sales.
                - The latest available record for each project is used for the stock snapshot.
                - Units not yet launched are excluded from launched-but-unsold units.
                - Monthly median PSF values of zero are treated as unavailable.
                - Monthly sales and launch figures are not annualised.
                """
            )


# ============================================================
# TAB 5 — NEW LAUNCH INTELLIGENCE
# ============================================================

with tab_new_launch:
    st.header("New Launch Intelligence")
    st.caption(
        "Project-level monitoring of take-up, sales velocity, launched stock "
        "and achieved pricing, based on the developer-sales dataset."
    )

    # This module uses the full monthly history to calculate cumulative
    # take-up and rolling sales velocity correctly. The selected reporting
    # period controls the trend chart, not the latest cumulative snapshot.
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

        # Compare every project's last update with the latest month in the
        # dataset. This avoids treating old project snapshots as current.
        latest_dataset_month = monthly_project["month"].max()
        latest_snapshot["snapshot_age_months"] = (
            (latest_dataset_month.year - latest_snapshot["month"].dt.year) * 12
            + latest_dataset_month.month
            - latest_snapshot["month"].dt.month
        )
        latest_snapshot["is_current_snapshot"] = (
            latest_snapshot["snapshot_age_months"] <= 2
        )
        latest_snapshot["reporting_status"] = latest_snapshot[
            "is_current_snapshot"
        ].map({True: "Current (within 2 months)", False: "Stale (>2 months)"})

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

            # Portfolio KPIs use only project snapshots within two months
            # of the dataset's latest reporting month. Stale projects remain
            # visible in the project table but are excluded from current totals.
            current_snapshot = latest_snapshot[
                latest_snapshot["is_current_snapshot"]
                & (~latest_snapshot["take_up_anomaly"])
            ].copy()
            stale_snapshot = latest_snapshot[
                ~latest_snapshot["is_current_snapshot"]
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
                f"Portfolio totals include {len(current_snapshot):,} current project snapshots "
                f"and exclude {len(stale_snapshot):,} stale snapshots and projects with "
                "sold units exceeding launched units."
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Current launched units", f"{total_launched_stock:,.0f}")
            k2.metric("Current sold units", f"{total_sold_stock:,.0f}")
            k3.metric("Weighted take-up", f"{weighted_take_up:.1f}%")
            k4.metric("Current launched-unsold", f"{total_remaining_stock:,.0f}")
            k5.metric("Stale project snapshots", f"{len(stale_snapshot):,}")

            with st.expander("Review stale snapshots and data-quality exceptions"):
                stale_columns = [
                    "project", "street", "district", "month",
                    "snapshot_age_months", "launched_to_date",
                    "sold_to_date", "remaining_launched_stock",
                ]
                if not stale_snapshot.empty:
                    st.markdown("**Stale project snapshots**")
                    st.dataframe(
                        stale_snapshot[stale_columns].sort_values(
                            "snapshot_age_months", ascending=False
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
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
                if stale_snapshot.empty and quality_issues.empty:
                    st.success("No stale snapshots or flagged data-quality exceptions.");

            st.divider()
            st.subheader("Project Take-up Rate")
            st.caption(
                "Ranked by cumulative sold units divided by cumulative launched units. "
                "Projects with fewer than 10 launched units are excluded from the ranking by default."
            )
            min_launched = st.slider(
                "Minimum launched units for ranking",
                min_value=1,
                max_value=100,
                value=10,
                step=1,
                key="launch_min_units",
            )
            ranked_projects = current_snapshot[
                (current_snapshot["launched_to_date"] >= min_launched)
                & (~current_snapshot["take_up_anomaly"])
            ].copy()

            if not ranked_projects.empty:
                takeup_top = ranked_projects.sort_values(
                    "take_up_rate_pct", ascending=False
                ).head(15)
                fig_takeup = px.bar(
                    takeup_top.sort_values("take_up_rate_pct"),
                    x="take_up_rate_pct",
                    y="project",
                    orientation="h",
                    hover_data=["launched_to_date", "sold_to_date", "remaining_launched_stock"],
                    title="Top 15 projects by take-up rate",
                    labels={"take_up_rate_pct": "Take-up rate (%)", "project": "Project"},
                )
                fig_takeup.update_layout(xaxis_range=[0, 100], height=600)
                st.plotly_chart(fig_takeup, use_container_width=True)

                low_takeup = ranked_projects.sort_values(
                    "take_up_rate_pct", ascending=True
                ).head(15)
                fig_low_takeup = px.bar(
                    low_takeup.sort_values("take_up_rate_pct", ascending=False),
                    x="take_up_rate_pct",
                    y="project",
                    orientation="h",
                    hover_data=["launched_to_date", "sold_to_date", "remaining_launched_stock"],
                    title="15 projects with the lowest take-up rates",
                    labels={"take_up_rate_pct": "Take-up rate (%)", "project": "Project"},
                )
                fig_low_takeup.update_layout(xaxis_range=[0, 100], height=600)
                st.plotly_chart(fig_low_takeup, use_container_width=True)
            else:
                st.info("No projects meet the minimum launched-unit threshold.")

            st.divider()
            st.subheader("Sales Velocity")
            # Calculate rolling three-month sales on continuous monthly history.
            # Reindex each project to a continuous monthly calendar so a
            # month with no reported sales is treated as zero, not skipped.
            velocity_frames = []
            for _, project_history in monthly_project.groupby(
                launch_keys, dropna=False, sort=False
            ):
                project_history = project_history.sort_values("month").copy()
                project_history = project_history.set_index("month")
                full_months = pd.date_range(
                    project_history.index.min(),
                    project_history.index.max(),
                    freq="MS",
                )
                project_history = project_history.reindex(full_months)
                project_history.index.name = "month"
                for key in launch_keys:
                    project_history[key] = project_history[key].ffill().bfill()
                for column in ["launched_in_month", "sold_in_month"]:
                    project_history[column] = project_history[column].fillna(0)
                for column in [
                    "launched_to_date", "sold_to_date",
                    "launched_unsold_units", "total_project_units",
                    "remaining_launched_stock",
                ]:
                    project_history[column] = project_history[column].ffill()
                project_history["median_psf"] = project_history["median_psf"].replace(
                    0, pd.NA
                )
                project_history["sales_velocity_3m"] = (
                    project_history["sold_in_month"].rolling(
                        3, min_periods=3
                    ).mean()
                )
                velocity_frames.append(project_history.reset_index())

            velocity_data = pd.concat(velocity_frames, ignore_index=True)
            velocity_data["month_period"] = velocity_data["month"].dt.to_period("M")
            velocity_data = velocity_data.sort_values(launch_keys + ["month_period"])

            if selected_period == "Last 10 quarters":
                velocity_quarters = sorted(velocity_data["month"].dt.to_period("Q").unique())[-10:]
            elif selected_period == "Last 5 years":
                velocity_quarters = sorted(velocity_data["month"].dt.to_period("Q").unique())[-20:]
            else:
                velocity_quarters = sorted(velocity_data["month"].dt.to_period("Q").unique())
            velocity_display = velocity_data[
                velocity_data["month"].dt.to_period("Q").isin(velocity_quarters)
            ].copy()

            project_choice_labels = latest_snapshot.apply(
                lambda row: f"{row['project']} — {row['street']} (D{row['district']})",
                axis=1,
            )
            project_label_map = dict(zip(project_choice_labels, latest_snapshot.index))
            selected_launch_label = st.selectbox(
                "Select a project for detailed launch analysis",
                project_choice_labels.tolist(),
                key="new_launch_project_selector",
            )
            selected_snapshot_index = project_label_map[selected_launch_label]
            selected_launch_row = latest_snapshot.loc[selected_snapshot_index]
            selected_launch_key = tuple(selected_launch_row[key] for key in launch_keys)

            selected_velocity = velocity_display.copy()
            for key, value in zip(launch_keys, selected_launch_key):
                if pd.isna(value):
                    selected_velocity = selected_velocity[selected_velocity[key].isna()]
                else:
                    selected_velocity = selected_velocity[selected_velocity[key] == value]
            selected_velocity = selected_velocity.sort_values("month")

            if not selected_velocity.empty:
                fig_velocity = px.bar(
                    selected_velocity,
                    x="month",
                    y="sold_in_month",
                    title=f"Monthly units sold — {selected_launch_row['project']}",
                    labels={"month": "Month", "sold_in_month": "Units sold"},
                )
                st.plotly_chart(fig_velocity, use_container_width=True)

                fig_rolling = px.line(
                    selected_velocity,
                    x="month",
                    y="sales_velocity_3m",
                    markers=True,
                    title="Three-month rolling average sales velocity",
                    labels={"month": "Month", "sales_velocity_3m": "Average units sold per month"},
                )
                st.plotly_chart(fig_rolling, use_container_width=True)

            st.divider()
            st.subheader("Remaining Launched Stock")
            stock_chart_data = ranked_projects.sort_values(
                "remaining_launched_stock", ascending=False
            ).head(15)
            fig_stock = px.bar(
                stock_chart_data.sort_values("remaining_launched_stock"),
                x="remaining_launched_stock",
                y="project",
                orientation="h",
                hover_data=["launched_to_date", "sold_to_date", "take_up_rate_pct"],
                title="Top 15 projects by remaining launched stock",
                labels={"remaining_launched_stock": "Remaining launched units", "project": "Project"},
            )
            fig_stock.update_layout(height=600)
            st.plotly_chart(fig_stock, use_container_width=True)

            st.divider()
            st.subheader("Project Risk Screening")
            st.caption(
                "Screening indicators only. Thresholds are adjustable and do not "
                "establish financial distress, developer default or purchaser risk."
            )

            r1, r2, r3, r4 = st.columns(4)
            weak_takeup_threshold = r1.number_input(
                "Weak take-up threshold (%)", min_value=1.0,
                max_value=90.0, value=30.0, step=5.0,
                key="risk_weak_takeup",
            )
            high_unsold_threshold = r2.number_input(
                "High unsold stock (units)", min_value=1,
                max_value=2000, value=100, step=10,
                key="risk_high_unsold",
            )
            overhang_threshold = r3.number_input(
                "Inventory overhang (months)", min_value=1.0,
                max_value=60.0, value=24.0, step=1.0,
                key="risk_overhang",
            )
            psf_move_threshold = r4.number_input(
                "Unusual PSF movement (%)", min_value=1.0,
                max_value=50.0, value=10.0, step=1.0,
                key="risk_psf_move",
            )

            velocity_latest = (
                velocity_data.sort_values("month")
                .groupby(launch_keys, dropna=False, as_index=False)
                .tail(1)[launch_keys + ["sales_velocity_3m"]]
            )
            risk = current_snapshot.merge(
                velocity_latest, on=launch_keys, how="left"
            )
            risk["inventory_overhang_months"] = (
                risk["remaining_launched_stock"]
                / risk["sales_velocity_3m"].where(
                    risk["sales_velocity_3m"] > 0
                )
            )

            risk["risk_reasons"] = ""
            risk.loc[
                risk["take_up_rate_pct"] < weak_takeup_threshold,
                "risk_reasons",
            ] += "Weak absorption; "
            risk.loc[
                risk["remaining_launched_stock"] >= high_unsold_threshold,
                "risk_reasons",
            ] += "High unsold stock; "
            risk.loc[
                risk["inventory_overhang_months"] >= overhang_threshold,
                "risk_reasons",
            ] += "High inventory overhang; "

            # Show the latest and preceding monthly median PSF observations.
            # A percentage movement is calculated only when the observations
            # are from consecutive calendar months. This avoids labelling a
            # multi-month gap as a one-month price movement.
            psf_history = monthly_project[
                monthly_project["median_psf"].notna()
                & (monthly_project["median_psf"] > 0)
            ].sort_values(launch_keys + ["month"])
            psf_latest_rows = (
                psf_history.groupby(launch_keys, dropna=False, sort=False)
                .tail(2)
            )
            psf_changes = []
            for _, hist in psf_latest_rows.groupby(
                launch_keys, dropna=False, sort=False
            ):
                hist = hist.sort_values("month")
                if len(hist) >= 1:
                    last_row = hist.iloc[-1]
                    row = {key: last_row[key] for key in launch_keys}
                    row["latest_psf_month"] = last_row["month"]
                    row["latest_median_psf"] = last_row["median_psf"]
                    row["previous_psf_month"] = pd.NaT
                    row["previous_median_psf"] = pd.NA
                    row["monthly_psf_change_pct"] = pd.NA

                    if len(hist) >= 2:
                        prev_row = hist.iloc[-2]
                        row["previous_psf_month"] = prev_row["month"]
                        row["previous_median_psf"] = prev_row["median_psf"]
                        month_gap = (
                            (last_row["month"].year - prev_row["month"].year) * 12
                            + last_row["month"].month - prev_row["month"].month
                        )
                        if month_gap == 1 and prev_row["median_psf"] > 0:
                            row["monthly_psf_change_pct"] = (
                                last_row["median_psf"] / prev_row["median_psf"] - 1
                            ) * 100
                    psf_changes.append(row)

            psf_columns = [
                "latest_psf_month", "latest_median_psf",
                "previous_psf_month", "previous_median_psf",
                "monthly_psf_change_pct",
            ]
            if psf_changes:
                risk = risk.merge(
                    pd.DataFrame(psf_changes), on=launch_keys, how="left"
                )
            else:
                for column in psf_columns:
                    risk[column] = pd.NA

            unusual_psf_move = (
                risk["monthly_psf_change_pct"].abs() >= psf_move_threshold
            ).fillna(False)
            risk.loc[
                unusual_psf_move,
                "risk_reasons",
            ] += "Unusual monthly PSF movement; "

            risk["risk_reasons"] = risk["risk_reasons"].str.strip().str.rstrip(";")
            risk_watchlist = risk[risk["risk_reasons"] != ""].copy()
            risk_watchlist = risk_watchlist.sort_values(
                ["remaining_launched_stock", "take_up_rate_pct"],
                ascending=[False, True],
            )

            q1, q2, q3 = st.columns(3)
            q1.metric(
                "Projects with weak take-up",
                f"{(risk['take_up_rate_pct'] < weak_takeup_threshold).sum():,}",
            )
            q2.metric(
                "Projects with high unsold stock",
                f"{(risk['remaining_launched_stock'] >= high_unsold_threshold).sum():,}",
            )
            q3.metric(
                "Projects flagged for review",
                f"{len(risk_watchlist):,}",
            )

            risk_columns = [
                "project", "street", "district", "month",
                "launched_to_date", "sold_to_date",
                "remaining_launched_stock", "take_up_rate_pct",
                "sales_velocity_3m", "inventory_overhang_months",
                "latest_psf_month", "latest_median_psf",
                "previous_psf_month", "previous_median_psf",
                "monthly_psf_change_pct", "risk_reasons",
            ]
            if not risk_watchlist.empty:
                st.dataframe(
                    risk_watchlist[risk_columns].rename(
                        columns={
                            "project": "Project",
                            "street": "Street",
                            "district": "District",
                            "month": "Snapshot month",
                            "launched_to_date": "Launched units",
                            "sold_to_date": "Sold units",
                            "remaining_launched_stock": "Unsold launched units",
                            "take_up_rate_pct": "Take-up (%)",
                            "sales_velocity_3m": "3M avg sales/month",
                            "inventory_overhang_months": "Overhang (months)",
                            "latest_psf_month": "Latest PSF month",
                            "latest_median_psf": "Latest median PSF (S$/sqft)",
                            "previous_psf_month": "Previous PSF month",
                            "previous_median_psf": "Previous median PSF (S$/sqft)",
                            "monthly_psf_change_pct": "1-month PSF change (%)",
                            "risk_reasons": "Screening reasons",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "Download project risk watchlist",
                    data=risk_watchlist[risk_columns].to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="project_risk_watchlist.csv",
                    mime="text/csv",
                )
            else:
                st.info("No current project snapshots meet the selected screening thresholds.")

            with st.expander("Risk-monitoring methodology"):
                st.markdown(
                    """
                    - Only project snapshots updated within two months of the latest dataset month are included.
                    - Weak absorption is flagged when cumulative take-up is below the selected threshold.
                    - High unsold stock is based on launched units less cumulative sold units.
                    - Inventory overhang is unsold launched units divided by the three-calendar-month average of monthly sales.
                    - Unusual PSF movement compares the latest two available positive monthly median PSF observations. It is descriptive and may reflect unit mix or small samples.
                    - Projects with sold units exceeding launched units are excluded from current portfolio risk calculations and shown in data-quality exceptions.
                    - Threshold breaches are prompts for further review, not findings of developer distress.
                    """
                )

            st.divider()
            st.subheader("Pricing Performance")
            selected_price_history = selected_launch_row
            price_history = monthly_project.copy()
            for key, value in zip(launch_keys, selected_launch_key):
                if pd.isna(value):
                    price_history = price_history[price_history[key].isna()]
                else:
                    price_history = price_history[price_history[key] == value]
            price_history = price_history[
                price_history["median_psf"].notna()
                & (price_history["median_psf"] > 0)
            ].sort_values("month")

            if not price_history.empty:
                first_valid_psf = price_history.iloc[0]["median_psf"]
                latest_valid_psf = price_history.iloc[-1]["median_psf"]
                psf_change = (
                    (latest_valid_psf / first_valid_psf - 1) * 100
                    if first_valid_psf > 0 else None
                )
                p1, p2, p3 = st.columns(3)
                p1.metric("Latest median PSF", format_psf(latest_valid_psf))
                p2.metric("First recorded median PSF", format_psf(first_valid_psf))
                p3.metric(
                    "Change since first recorded month",
                    f"{psf_change:+.1f}%" if psf_change is not None else "N/A",
                )

                fig_price_history = px.line(
                    price_history,
                    x="month",
                    y="median_psf",
                    markers=True,
                    title=f"Monthly median PSF — {selected_launch_row['project']}",
                    labels={"month": "Month", "median_psf": "Median PSF (S$)"},
                )
                st.plotly_chart(fig_price_history, use_container_width=True)
            else:
                st.info("No valid monthly median PSF observations for this project.")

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
            st.download_button(
                "Download New Launch Intelligence scorecard",
                data=scorecard[score_columns].to_csv(index=False).encode("utf-8"),
                file_name="new_launch_intelligence.csv",
                mime="text/csv",
            )

            with st.expander("Definitions and methodology"):
                st.markdown(
                    """
                    - **Take-up rate:** cumulative units sold divided by cumulative units launched.
                    - **Remaining launched stock:** cumulative launched units less cumulative sold units; unlaunched units are excluded.
                    - **Sales velocity:** monthly units sold and the rolling three-month average of monthly sales.
                    - **Average monthly sales since launch:** cumulative units sold divided by the number of months from first recorded launch to the latest snapshot month.
                    - **Pricing performance:** change in monthly median PSF between the first and latest available observations. This is not a quality-adjusted index and can be affected by unit mix.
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
