
import pandas as pd
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load transaction data
df = pd.read_csv(DATA_DIR / "property_transactions.csv")

# Convert dates and ensure numeric fields are usable
df["contract_date"] = pd.to_datetime(df["contract_date"], errors="coerce")
df["psf"] = pd.to_numeric(df["psf"], errors="coerce")
df["no_of_units"] = pd.to_numeric(df["no_of_units"], errors="coerce")

# Remove records that cannot be used for price analysis
df = df.dropna(
    subset=[
        "contract_date",
        "market_segment",
        "area_type",
        "psf"
    ]
)

df = df[df["psf"] > 0]

# Derive quarter directly from contract date
df["quarter"] = df["contract_date"].dt.to_period("Q").astype(str)

# Aggregate by quarter, region and area type
summary = (
    df.groupby(
        ["quarter", "market_segment", "area_type"],
        as_index=False
    )
    .agg(
        median_psf=("psf", "median"),
        average_psf=("psf", "mean"),
        transaction_records=("psf", "size"),
        units=("no_of_units", "sum")
    )
)

# Flag the latest quarter as potentially incomplete
latest_quarter = df["contract_date"].max().to_period("Q")
summary["quarter_status"] = summary["quarter"].apply(
    lambda q: "Partial" if pd.Period(q, freq="Q") == latest_quarter else "Completed"
)

# Sort chronologically
summary["_sort"] = summary["quarter"].apply(
    lambda q: pd.Period(q, freq="Q")
)
summary = summary.sort_values(
    ["_sort", "market_segment", "area_type"]
).drop(columns="_sort")

# Save summary
output_file = DATA_DIR / "quarterly_psf_summary.csv"
summary.to_csv(output_file, index=False)

print("Quarterly analysis dataset created.")
print("Saved to:", output_file)
print("\nLatest quarters:")
print(summary.tail(12).to_string(index=False))
